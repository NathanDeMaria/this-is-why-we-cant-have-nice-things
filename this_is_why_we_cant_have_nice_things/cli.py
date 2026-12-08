"""
    uv run python -m this_is_why_we_cant_have_nice_things.cli run --first 2014 --last 2026

Reads `data/plays` (see `load`), writes to `out/`:

- `coaches.csv` / `coaches.md`: the coach table.
- `seasons.csv`: the same numbers by season, and how much of each season's
  ledger could be read.
- `calls.csv`: every charged timeout with its kind and value.
- `diagnostics.json`: how the win probability model scores, how often
  teams ran out of timeouts when they needed one, and the timeout value
  model's predictions against what one more timeout actually bought.
"""

import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import fire
import numpy as np
from threadpoolctl import threadpool_limits

from . import leverage, report, value, wp
from .classify import classify
from .coaches import Coaches
from .dataset import WP_FEATURES, WP_MONOTONE, build, read_pregame, wp_features
from .ledger import NameMap
from .load import DEFAULT_ROOT, load_end_of_play, load_season

# Late and close: the second half's last five minutes, within one score.
LATE = 300
CLOSE = 8


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def run(
    first: int = 2014,
    last: int = 2026,
    min_games: int = 24,
    out: str = "out",
    threads: int = 4,
    root: str = str(DEFAULT_ROOT),
) -> None:
    logging.getLogger("lucky_ones").setLevel(logging.ERROR)
    started = time.time()

    def say(message: str) -> None:
        print(f"[{time.time() - started:6.0f}s] {message}", flush=True)

    seasons = range(first, last + 1)

    def load(season: int):
        return load_season(season, Path(root))

    def load_end(season: int):
        return load_end_of_play(season, Path(root))

    names = NameMap(g for s in seasons for g in load(s))
    say("learned team names")
    built = build(seasons, load, load_end, names, read_pregame(), Coaches())
    s, g = built.snaps, built.games
    say(f"built {len(s):,} snaps, {len(built.calls):,} timeouts")

    season = g.season[s.game]
    X = wp_features(s, g)
    won = (s.home_won == s.offense_home).astype(float)
    with threadpool_limits(threads):
        model = wp.fit_clock(X, won, season, WP_FEATURES, WP_MONOTONE)
        say("fit win probability")
        p = model.predict(X, season)
        o = value.opportunities(model, s, g)
        y_home, y_away = value.first_time_short(s, o)
        say("priced the clock")
        value_model = value.fit_value(built, y_home, y_away)
        say("fit timeout value")
        values = value.call_values(value_model, built, built.calls)
        clock_values = value.clock_values(model, built, built.calls)
        swing = leverage.leverage(model, s, g)
        say("measured leverage")
    high_leverage = leverage.threshold(swing)
    snap_of = np.array([c.snap for c in built.calls])
    valued = classify(built.calls, values, clock_values, swing[snap_of], high_leverage)
    say("valued timeouts")

    margin = np.where(s.offense_home, s.home_lead, -s.home_lead)
    late = (s.period == 4) & (s.clock <= LATE) & (np.abs(margin) <= CLOSE)
    half_start = np.r_[
        True,
        (s.game[1:] != s.game[:-1]) | ((s.period[1:] >= 3) != (s.period[:-1] >= 3)),
    ]
    readable = report.readable_calls(valued, built.team_games)
    realised = {
        id(v): (y_home if v.call.caller_home else y_away)[v.call.snap] for v in readable
    }
    by_kind: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_period: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for v in readable:
        pair = (v.value, realised[id(v)])
        by_kind[v.kind.value].append(pair)
        by_period[v.call.period].append(pair)

    def summary(pairs: list[tuple[float, float]]) -> dict:
        predicted, actual = np.array(pairs).T
        return {
            "n": len(pairs),
            "mean_value_pts": round(100 * predicted.mean(), 3),
            "mean_realised_pts": round(100 * actual.mean(), 3),
        }

    diagnostics = {
        "seconds_saved": {
            "offense": value.OFFENSE_SAVES,
            "defense": value.DEFENSE_SAVES,
        },
        "snaps": int(len(s)),
        "high_leverage_swing_pts": round(100 * high_leverage, 2),
        "win_probability_brier_out_of_fold": {
            "all": _brier(p, won),
            "q4_last_5_within_8": _brier(p[late], won[late]),
        },
        "team_halves_that_ran_short_pct": round(
            100 * float(np.mean(np.r_[y_home[half_start], y_away[half_start]] > 0)), 2
        ),
        "value_by_kind": {k: summary(v) for k, v in sorted(by_kind.items())},
        "value_by_quarter": {q: summary(v) for q, v in sorted(by_period.items())},
    }
    rows = report.call_rows(valued, built.team_games)
    diagnostics["reliability_even_vs_odd_seasons"] = [
        report.reliability(rows, built.team_games, span)
        for span in (range(first, last + 1), range(first, min(last, 2023) + 1))
    ]

    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    report.write_csv(
        [
            {"game_id": g, "team": t, "season": s, "coach": c, "readable": ok}
            for g, t, s, c, ok in built.team_games
        ],
        folder / "team_games.csv",
    )
    table = report.coach_table(valued, built.team_games, min_games)
    report.write_csv(table, folder / "coaches.csv")
    (folder / "coaches.md").write_text(report.markdown(table))
    report.write_csv(
        report.season_table(valued, built.team_games), folder / "seasons.csv"
    )
    report.write_csv(report.calls_rows(valued, built.team_games), folder / "calls.csv")
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    say(f"wrote {folder}")
    print(json.dumps(diagnostics, indent=2))


def reliability(
    out: str = "out/full",
    first: int = 2014,
    last: int = 2026,
    min_games: int = 12,
    root: str = str(DEFAULT_ROOT),
) -> None:
    """
    The even-vs-odd-season check on a finished run's `calls.csv`. Rebuilds
    `team_games.csv` (the ledger only, no models) if the run predates it.
    """
    logging.getLogger("lucky_ones").setLevel(logging.ERROR)
    folder = Path(out)
    games_path = folder / "team_games.csv"
    if not games_path.exists():
        seasons = range(first, last + 1)
        names = NameMap(g for s in seasons for g in load_season(s, Path(root)))
        built = build(
            seasons,
            lambda s: load_season(s, Path(root)),
            lambda s: load_end_of_play(s, Path(root)),
            names,
            read_pregame(),
            Coaches(),
        )
        report.write_csv(
            [
                {"game_id": g, "team": t, "season": s, "coach": c, "readable": ok}
                for g, t, s, c, ok in built.team_games
            ],
            games_path,
        )
    with games_path.open() as f:
        team_games = [
            (
                r["game_id"],
                r["team"],
                int(r["season"]),
                r["coach"] or None,
                r["readable"] == "True",
            )
            for r in csv.DictReader(f)
        ]
    with (folder / "calls.csv").open() as f:
        rows = [
            report.CallRow(
                r["coach"], int(r["season"]), r["kind"], float(r["value_pts"]) / 100
            )
            for r in csv.DictReader(f)
            if r["readable"] == "True" and r["status"] == "charged" and r["coach"]
        ]
    for span in (range(first, last + 1), range(first, min(last, 2023) + 1)):
        print(json.dumps(report.reliability(rows, team_games, span, min_games)))


if __name__ == "__main__":
    fire.Fire({"run": run, "reliability": reliability})
