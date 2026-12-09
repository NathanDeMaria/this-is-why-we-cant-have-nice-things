"""
The coach table, and the by-season numbers that say how far to trust it.

A team-game counts only where the ledger can be read for that team: not a
2024-25 game whose text writes every timeout to the home team, and not a
game where either of the team's halves came out over three. Its timeouts
and its games leave together, so a rate is never a full numerator over a
thinned denominator.
"""

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from say_youll_remember_me import coaching_staffs

from .classify import BAD, Kind, Valued
from .dataset import TeamGame
from .ledger import Status

KINDS = tuple(Kind)


def team_names() -> dict[str, str]:
    return {staff.espn_id: staff.team for staff in coaching_staffs()}


def readable_calls(
    valued: Sequence[Valued], team_games: Sequence[TeamGame]
) -> list[Valued]:
    readable = {(t.game_id, t.team) for t in team_games if t.readable}
    return [
        v
        for v in valued
        if v.call.status is Status.CHARGED
        and (v.call.game_id, v.call.caller) in readable
    ]


# Pregame win probability is cut into fifths for "expected": strong teams
# call fewer "not ready" timeouts (2.2 a game in the weakest fifth, 1.55 in
# the strongest, 2014-20) but each costs about five times as much, because
# their games are close late and they can use the time.
STRENGTH_BANDS = 5


def _band(pregame: float | None) -> int | None:
    if pregame is None:
        return None
    return min(STRENGTH_BANDS - 1, int(pregame * STRENGTH_BANDS))


def _mean_se(xs: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / max(1, n - 1)
    return mean, math.sqrt(var / n)


def coach_table(
    valued: Sequence[Valued], team_games: Sequence[TeamGame], min_games: int
) -> list[dict]:
    """
    One row per head coach with `min_games` readable games.

    `expected_*` is what an average coach did in the same games: for each of
    the coach's team-games, the league's average over readable FBS
    team-games of the same season and pregame strength fifth (the season's
    average where there's no pregame probability), averaged over the
    coach's games. `excess_*` is the coach's figure minus that.
    """
    names = team_names()
    coached = [t for t in team_games if t.readable and t.coach]
    calls: dict[str, list[Valued]] = defaultdict(list)
    not_ready: Counter[tuple[str, str]] = Counter()
    lost: Counter[tuple[str, str]] = Counter()
    for v in readable_calls(valued, team_games):
        if v.call.coach:
            calls[v.call.coach].append(v)
        if v.kind in BAD:
            not_ready[(v.call.game_id, v.call.caller)] += 1
            lost[(v.call.game_id, v.call.caller)] += v.value

    cells: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for t in coached:
        key = (t.game_id, t.team)
        pair = (not_ready[key], lost[key])
        cells[(t.season, _band(t.pregame))].append(pair)
        cells[(t.season, None, "season")].append(pair)

    def expected(t: TeamGame) -> tuple[float, float]:
        band = _band(t.pregame)
        pairs = cells[(t.season, band)] if band is not None else []
        if not pairs:
            pairs = cells[(t.season, None, "season")]
        return (
            sum(p[0] for p in pairs) / len(pairs),
            sum(p[1] for p in pairs) / len(pairs),
        )

    by_coach: dict[str, list[TeamGame]] = defaultdict(list)
    for t in coached:
        by_coach[t.coach].append(t)  # type: ignore[index]

    rows = []
    for coach, played in by_coach.items():
        n_games = len(played)
        if n_games < min_games:
            continue
        mine = calls[coach]
        kinds = Counter(v.kind for v in mine)
        keys = [(t.game_id, t.team) for t in played]
        exp = [expected(t) for t in played]
        teams = Counter(names.get(t.team, t.team) for t in played)
        seasons = [t.season for t in played]
        nr_mean, nr_se = _mean_se([not_ready[k] for k in keys])
        lost_mean, lost_se = _mean_se([lost[k] for k in keys])
        nr_x, nr_x_se = _mean_se([not_ready[k] - e[0] for k, e in zip(keys, exp)])
        lost_x, lost_x_se = _mean_se([lost[k] - e[1] for k, e in zip(keys, exp)])
        row = {
            "coach": coach,
            "teams": ", ".join(t for t, _ in teams.most_common()),
            "first_season": min(seasons),
            "last_season": max(seasons),
            "seasons": f"{min(seasons)}-{max(seasons)}",
            "games": n_games,
            "timeouts": len(mine),
            "timeouts_per_game": len(mine) / n_games,
        }
        for kind in KINDS:
            row[f"{kind.value}_n"] = kinds[kind]
            row[f"{kind.value}_pct"] = 100 * kinds[kind] / len(mine) if mine else 0.0
        row["bad_n"] = sum(kinds[k] for k in BAD)
        row["not_ready_per_game"] = nr_mean
        row["not_ready_se"] = nr_se
        row["expected_not_ready_per_game"] = sum(e[0] for e in exp) / n_games
        row["excess_not_ready_per_game"] = nr_x
        row["excess_not_ready_se"] = nr_x_se
        row["wp_lost_per_game_pts"] = 100 * lost_mean
        row["wp_lost_se_pts"] = 100 * lost_se
        row["expected_wp_lost_per_game_pts"] = 100 * sum(e[1] for e in exp) / n_games
        row["excess_wp_lost_per_game_pts"] = 100 * lost_x
        row["excess_wp_lost_se_pts"] = 100 * lost_x_se
        rows.append(row)
    rows.sort(key=lambda r: -r["excess_not_ready_per_game"])
    return rows


def season_table(
    valued: Sequence[Valued], team_games: Sequence[TeamGame]
) -> list[dict]:
    """Per season: how much of the ledger is readable, and the kinds per game."""
    team_games_by_season: Counter[int] = Counter()
    readable_by_season: Counter[int] = Counter()
    for t in team_games:
        team_games_by_season[t.season] += 1
        readable_by_season[t.season] += t.readable
    kinds: dict[int, Counter[Kind]] = defaultdict(Counter)
    lost: Counter[int] = Counter()
    for v in readable_calls(valued, team_games):
        kinds[v.call.season][v.kind] += 1
        if v.kind in BAD:
            lost[v.call.season] += v.value
    rows = []
    for season in sorted(team_games_by_season):
        n = readable_by_season[season]
        row = {
            "season": season,
            "team_games": team_games_by_season[season],
            "readable_pct": 100 * n / team_games_by_season[season],
            "timeouts_per_team_game": sum(kinds[season].values()) / max(1, n),
        }
        for kind in KINDS:
            row[f"{kind.value}_per_team_game"] = kinds[season][kind] / max(1, n)
        row["wp_lost_per_team_game_pts"] = 100 * lost[season] / max(1, n)
        rows.append(row)
    return rows


class CallRow(NamedTuple):
    """What `reliability` needs of a readable charged timeout."""

    coach: str
    season: int
    kind: str
    value: float


def call_rows(
    valued: Sequence[Valued], team_games: Sequence[TeamGame]
) -> list[CallRow]:
    return [
        CallRow(v.call.coach, v.call.season, v.kind.value, v.value)
        for v in readable_calls(valued, team_games)
        if v.call.coach
    ]


def reliability(
    calls: Sequence[CallRow],
    team_games: Sequence[TeamGame],
    seasons: range,
    min_games: int = 12,
) -> dict:
    """
    Whether a coach's numbers repeat: each coach's rates in even seasons
    against odd ones, correlated across coaches with `min_games` readable
    games in both. Near zero means the table is ranking noise.
    """
    bad_kinds = {k.value for k in BAD}
    games: Counter[tuple[str, int]] = Counter()
    for t in team_games:
        if t.readable and t.coach and t.season in seasons:
            games[(t.coach, t.season % 2)] += 1
    timeouts: Counter[tuple[str, int]] = Counter()
    bad: Counter[tuple[str, int]] = Counter()
    lost: Counter[tuple[str, int]] = Counter()
    for row in calls:
        if row.season not in seasons:
            continue
        key = (row.coach, row.season % 2)
        timeouts[key] += 1
        if row.kind in bad_kinds:
            bad[key] += 1
            lost[key] += row.value
    coaches = sorted(
        c
        for c in {c for c, _ in games}
        if min(games[(c, 0)], games[(c, 1)]) >= min_games
    )

    def corr(counter: Counter) -> float:
        a = [counter[(c, 0)] / games[(c, 0)] for c in coaches]
        b = [counter[(c, 1)] / games[(c, 1)] for c in coaches]
        if len(coaches) < 3:
            return math.nan
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        va = sum((x - ma) ** 2 for x in a)
        vb = sum((y - mb) ** 2 for y in b)
        return cov / math.sqrt(va * vb) if va and vb else math.nan

    return {
        "seasons": f"{seasons.start}-{seasons.stop - 1}",
        "coaches": len(coaches),
        "min_games_each_half": min_games,
        "timeouts_per_game": round(corr(timeouts), 3),
        "not_ready_per_game": round(corr(bad), 3),
        "wp_lost_per_game": round(corr(lost), 3),
    }


def write_csv(rows: Sequence[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: Sequence[dict]) -> str:
    kinds = " | ".join(kind.value.replace("_", " ") for kind in KINDS)
    header = (
        f"| coach | teams | seasons | games | timeouts | {kinds} "
        "| WP lost / game (pts) |\n"
        "|---|---|---|--:|--:|" + "--:|" * len(KINDS) + "--:|\n"
    )

    def cell(row: dict, kind: Kind) -> str:
        return f"{row[f'{kind.value}_n']} ({row[f'{kind.value}_pct']:.0f}%)"

    lines = [
        f"| {r['coach']} | {r['teams']} | {r['seasons']} | {r['games']} "
        f"| {r['timeouts']} | "
        + " | ".join(cell(r, kind) for kind in KINDS)
        + f" | {r['wp_lost_per_game_pts']:.2f} ± {r['wp_lost_se_pts']:.2f} |"
        for r in rows
    ]
    return header + "\n".join(lines) + "\n"


def calls_rows(valued: Sequence[Valued], team_games: Sequence[TeamGame]) -> list[dict]:
    readable = {(t.game_id, t.team) for t in team_games if t.readable}
    out = []
    for v in valued:
        c, s = v.call, v.call.state
        out.append(
            {
                "game_id": c.game_id,
                "season": c.season,
                "played_on": c.played_on,
                "caller": c.caller,
                "coach": c.coach,
                "status": c.status.value,
                "readable": (c.game_id, c.caller) in readable,
                "period": c.period,
                "clock": f"{c.clock // 60}:{c.clock % 60:02d}",
                "caller_on_offense": c.caller_on_offense,
                "caller_timeouts_before": c.caller_timeouts,
                "opponent_timeouts": c.opponent_timeouts,
                "clock_running": c.clock_running,
                "next_play_type": c.next_play_type,
                "next_play_past_flags": c.next_play_past_flags,
                "down": s.down,
                "distance": s.distance,
                "yardline": s.yardline,
                "home_score": s.home_score,
                "away_score": s.away_score,
                "kind": v.kind.value,
                "value_pts": round(100 * v.value, 3),
                "clock_value_pts": round(100 * v.clock_value, 3),
                "leverage_pts": round(100 * v.leverage, 3),
            }
        )
    return out
