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
from .ledger import Status

KINDS = tuple(Kind)


def team_names() -> dict[str, str]:
    return {staff.espn_id: staff.team for staff in coaching_staffs()}


def readable_calls(
    valued: Sequence[Valued], team_games: Sequence[tuple]
) -> list[Valued]:
    readable = {(g, t) for g, t, _, _, ok in team_games if ok}
    return [
        v
        for v in valued
        if v.call.status is Status.CHARGED
        and (v.call.game_id, v.call.caller) in readable
    ]


def coach_table(
    valued: Sequence[Valued], team_games: Sequence[tuple], min_games: int
) -> list[dict]:
    names = team_names()
    games: dict[str, set[tuple[str, str]]] = defaultdict(set)
    teams: dict[str, Counter[str]] = defaultdict(Counter)
    seasons: dict[str, set[int]] = defaultdict(set)
    for game_id, team, season, coach, ok in team_games:
        if ok and coach:
            games[coach].add((game_id, team))
            teams[coach][names.get(team, team)] += 1
            seasons[coach].add(season)

    calls: dict[str, list[Valued]] = defaultdict(list)
    for v in readable_calls(valued, team_games):
        if v.call.coach:
            calls[v.call.coach].append(v)

    rows = []
    for coach, played in games.items():
        n_games = len(played)
        if n_games < min_games:
            continue
        mine = calls[coach]
        kinds = Counter(v.kind for v in mine)
        lost: Counter[tuple[str, str]] = Counter()
        for v in mine:
            if v.kind in BAD:
                lost[(v.call.game_id, v.call.caller)] += v.value
        per_game = [lost[g] for g in played]
        mean = sum(per_game) / n_games
        var = sum((x - mean) ** 2 for x in per_game) / max(1, n_games - 1)
        row = {
            "coach": coach,
            "teams": ", ".join(t for t, _ in teams[coach].most_common()),
            "seasons": f"{min(seasons[coach])}-{max(seasons[coach])}",
            "games": n_games,
            "timeouts": len(mine),
            "timeouts_per_game": len(mine) / n_games,
        }
        for kind in KINDS:
            row[f"{kind.value}_n"] = kinds[kind]
            row[f"{kind.value}_pct"] = 100 * kinds[kind] / len(mine) if mine else 0.0
        row["bad_n"] = sum(kinds[k] for k in BAD)
        row["wp_lost_per_game_pts"] = 100 * mean
        row["wp_lost_se_pts"] = 100 * math.sqrt(var / n_games)
        rows.append(row)
    rows.sort(key=lambda r: -r["wp_lost_per_game_pts"])
    return rows


def season_table(valued: Sequence[Valued], team_games: Sequence[tuple]) -> list[dict]:
    """Per season: how much of the ledger is readable, and the kinds per game."""
    team_games_by_season: Counter[int] = Counter()
    readable_by_season: Counter[int] = Counter()
    for _, _, season, _, ok in team_games:
        team_games_by_season[season] += 1
        readable_by_season[season] += ok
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


def call_rows(valued: Sequence[Valued], team_games: Sequence[tuple]) -> list[CallRow]:
    return [
        CallRow(v.call.coach, v.call.season, v.kind.value, v.value)
        for v in readable_calls(valued, team_games)
        if v.call.coach
    ]


def reliability(
    calls: Sequence[CallRow],
    team_games: Sequence[tuple],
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
    for _, _, season, coach, ok in team_games:
        if ok and coach and season in seasons:
            games[(coach, season % 2)] += 1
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
    header = (
        "| coach | teams | seasons | games | timeouts | clock | icing | high leverage "
        "| offense not ready | defense not ready | WP lost / game (pts) |\n"
        "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|\n"
    )

    def cell(row: dict, kind: Kind) -> str:
        return f"{row[f'{kind.value}_n']} ({row[f'{kind.value}_pct']:.0f}%)"

    lines = [
        f"| {r['coach']} | {r['teams']} | {r['seasons']} | {r['games']} "
        f"| {r['timeouts']} | {cell(r, Kind.CLOCK)} | {cell(r, Kind.ICING)} "
        f"| {cell(r, Kind.HIGH_LEVERAGE)} | {cell(r, Kind.OFFENSE_NOT_READY)} "
        f"| {cell(r, Kind.DEFENSE_NOT_READY)} "
        f"| {r['wp_lost_per_game_pts']:.2f} ± {r['wp_lost_se_pts']:.2f} |"
        for r in rows
    ]
    return header + "\n".join(lines) + "\n"


def calls_rows(valued: Sequence[Valued], team_games: Sequence[tuple]) -> list[dict]:
    readable = {(g, t) for g, t, _, _, ok in team_games if ok}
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
