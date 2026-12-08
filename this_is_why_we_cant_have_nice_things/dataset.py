"""
The snaps and the timeouts, as arrays, built once from the plays.

- `Snaps`: every regulation scrimmage snap -- clock, score, field, each
  side's timeouts left, whether the play before it left the clock running.
  Columns, not rows, because everything downstream prices the same snaps
  again with the clock moved: the win probability fit, what a stopped clock
  is worth, what a timeout is worth later.
- `Call`: every charged timeout, pointing at the snap it was called before.

Two feature sets read them. `wp_features` is the offense's side with no
timeouts in it -- the win probability model. `team_features` is one team's
side, with both teams' timeouts -- the timeout value model, asked once for
each team at every snap.
"""

import math
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq
from lucky_ones import GamePlays
from lucky_ones.plays import Play
from lucky_ones.state import GameState

from .coaches import Coaches
from .ledger import (
    SPENT,
    TIMEOUTS_PER_HALF,
    Called,
    NameMap,
    Status,
    half_of,
    snaps,
    timeouts,
    unreadable,
)
from .load import EndOfPlay

PERIOD_SECONDS = 900
HALF_SECONDS = 2 * PERIOD_SECONDS
GAME_SECONDS = 4 * PERIOD_SECONDS

# Rule changes that move what the clock is worth: from 2023 the clock no
# longer stops on a first down outside the last two minutes of a half, and
# from 2024 there's a two-minute timeout.
FIRST_DOWN_CLOCK_SEASON = 2023
TWO_MINUTE_TIMEOUT_SEASON = 2024

WP_FEATURES: tuple[str, ...] = (
    "margin",
    "margin_per_root",
    "game_left",
    "half_left",
    "second_half",
    "down",
    "log_distance",
    "yardline",
    "offense_home",
    "pregame_logit",
    "receives_second_half",
    "first_down_clock_rule",
    "two_minute_timeout",
)
WP_MONOTONE = {"margin": 1, "margin_per_root": 1, "yardline": 1, "pregame_logit": 1}

TEAM_FEATURES: tuple[str, ...] = (
    "lead",
    "lead_per_root",
    "game_left",
    "half_left",
    "second_half",
    "has_ball",
    "down",
    "log_distance",
    "yardline",
    "home",
    "pregame_logit",
    "receives_second_half",
    "timeouts",
    "opponent_timeouts",
    "first_down_clock_rule",
    "two_minute_timeout",
)
# The more timeouts a team already has, the less often one more is the one
# it runs out of.
TEAM_MONOTONE = {"timeouts": -1}

DEFAULT_REPLAY = (
    Path.home() / ".cassandra" / "replays" / "ncaafb" / "glicko_margin_units.parquet"
)

# A play after which the clock keeps running, unless it went out of bounds,
# scored, turned the ball over or drew a flag. The text says "out of bounds"
# on about 3% of runs and catches, surely fewer than really went out, so
# this leans toward "running".
_RUNNING = {
    "Rush",
    "Pass Reception",
    "Pass Completion",
    "Sack",
    "Fumble Recovery (Own)",
    "Fumble",
}
_OUT_OF_BOUNDS = re.compile(r"out[- ]of[- ]bounds|\bran ob\b|\bpushed ob\b", re.I)

# A play takes about six seconds off the clock (2026, where the feed has
# both the snap and the end-of-play clock).
PLAY_SECONDS = 6


def clock_running(play: Play | None, period: int) -> bool:
    if play is None or play.period != period:
        return False
    if play.play_type not in _RUNNING:
        return False
    if play.scoring_play or play.is_turnover or play.is_penalty:
        return False
    return not _OUT_OF_BOUNDS.search(play.text or "")


class Pregame(NamedTuple):
    home_win_probability: float
    neutral_site: bool
    played_on: date


def read_pregame(path: Path = DEFAULT_REPLAY) -> dict[str, Pregame]:
    """cassandra's pregame home win probability per ESPN game id."""
    table = pq.read_table(
        path, columns=["game_id", "team1_win_prob", "neutral_site", "date"]
    )
    return {
        row["game_id"]: Pregame(
            home_win_probability=row["team1_win_prob"],
            neutral_site=bool(row["neutral_site"]),
            played_on=row["date"].date(),
        )
        for row in table.to_pylist()
        if row["team1_win_prob"] is not None
    }


class Game(NamedTuple):
    game_id: str
    season: int
    home_team_id: str
    away_team_id: str
    played_on: date | None

    def opponent(self, team: str) -> str:
        return self.away_team_id if team == self.home_team_id else self.home_team_id


class Games(NamedTuple):
    """Per-game columns the features read, indexed like `Built.games`."""

    home_logit: np.ndarray
    """Pregame log-odds of the home team winning; NaN where there's none."""
    neutral: np.ndarray
    receiver_home: np.ndarray
    """+1 if the home team gets the second-half kickoff, -1 away, 0 unknown."""
    season: np.ndarray


class Snaps(NamedTuple):
    game: np.ndarray
    period: np.ndarray
    clock: np.ndarray
    offense_home: np.ndarray
    home_lead: np.ndarray
    """Home score minus away score before the snap."""
    down: np.ndarray
    distance: np.ndarray
    yardline: np.ndarray
    """The offense's: 1 is its own 1-yard line."""
    home_timeouts: np.ndarray
    away_timeouts: np.ndarray
    running_before: np.ndarray
    """The play before this snap left the clock running: a timeout could
    have stopped it, and the snap would have come with more time left."""
    ran_out: np.ndarray
    """This was the last snap of the 2nd or 4th quarter and the clock ran
    out on it: a timeout after it would have bought one more snap."""
    end_offense_home: np.ndarray
    end_down: np.ndarray
    end_distance: np.ndarray
    end_yardline: np.ndarray
    """Where `ran_out` plays left the ball."""
    play: np.ndarray
    """What was run from this snap: `SCRIMMAGE`, `PUNT` or `FIELD_GOAL`."""
    home_won: np.ndarray
    readable: np.ndarray
    """The game's timeouts can be read (`ledger.unreadable`), so the
    timeouts-left columns mean something."""

    def __len__(self) -> int:
        return len(self.game)

    def take(self, rows: np.ndarray, **replace: np.ndarray) -> Snaps:
        """Snaps `rows`, with any column swapped for a counterfactual."""
        return Snaps(
            **{
                name: replace[name] if name in replace else getattr(self, name)[rows]
                for name in Snaps._fields
            }
        )


SCRIMMAGE, PUNT, FIELD_GOAL = 0, 1, 2


def play_kind(play_type: str | None) -> int:
    lowered = (play_type or "").lower()
    if "punt" in lowered:
        return PUNT
    if "field goal" in lowered:
        return FIELD_GOAL
    return SCRIMMAGE


def _seconds_left(period, clock):
    game_left = np.maximum(0, (4 - period) * PERIOD_SECONDS + clock)
    half_end = np.where(period <= 2, 2, 4)
    half_left = np.maximum(0, (half_end - period) * PERIOD_SECONDS + clock)
    return game_left, half_left


def _eras(season):
    return (
        (season >= FIRST_DOWN_CLOCK_SEASON).astype(float),
        (season >= TWO_MINUTE_TIMEOUT_SEASON).astype(float),
    )


def wp_features(
    s: Snaps,
    g: Games,
    *,
    rows: np.ndarray | None = None,
    clock: np.ndarray | None = None,
    period: np.ndarray | None = None,
) -> np.ndarray:
    """`WP_FEATURES` for snaps `rows` (all if None), optionally re-clocked."""
    idx = np.arange(len(s)) if rows is None else rows
    period = s.period[idx] if period is None else period
    clock = s.clock[idx] if clock is None else clock
    game = s.game[idx]
    side = np.where(s.offense_home[idx], 1.0, -1.0)
    margin = side * s.home_lead[idx]
    game_left, half_left = _seconds_left(period, clock)
    era1, era2 = _eras(g.season[game])
    return np.column_stack(
        [
            margin,
            margin / np.sqrt(game_left + 1.0),
            game_left / GAME_SECONDS,
            half_left / HALF_SECONDS,
            (period >= 3).astype(float),
            s.down[idx],
            np.log1p(np.maximum(0, s.distance[idx])),
            s.yardline[idx] / 100.0,
            np.where(g.neutral[game], 0.0, side),
            side * g.home_logit[game],
            np.where(period <= 2, side * g.receiver_home[game], 0.0),
            era1,
            era2,
        ]
    )


def team_features(
    s: Snaps,
    g: Games,
    team_home: np.ndarray,
    *,
    rows: np.ndarray | None = None,
    clock: np.ndarray | None = None,
    timeouts: np.ndarray | None = None,
    opponent_timeouts: np.ndarray | None = None,
) -> np.ndarray:
    """`TEAM_FEATURES` for snaps `rows`, from the home team's side where
    `team_home` is True and the away team's where it's False."""
    idx = np.arange(len(s)) if rows is None else rows
    period = s.period[idx]
    clock = s.clock[idx] if clock is None else clock
    game = s.game[idx]
    side = np.where(team_home, 1.0, -1.0)
    lead = side * s.home_lead[idx]
    has_ball = s.offense_home[idx] == team_home
    game_left, half_left = _seconds_left(period, clock)
    own = np.where(team_home, s.home_timeouts[idx], s.away_timeouts[idx])
    theirs = np.where(team_home, s.away_timeouts[idx], s.home_timeouts[idx])
    era1, era2 = _eras(g.season[game])
    return np.column_stack(
        [
            lead,
            lead / np.sqrt(game_left + 1.0),
            game_left / GAME_SECONDS,
            half_left / HALF_SECONDS,
            (period >= 3).astype(float),
            np.where(has_ball, 1.0, -1.0),
            s.down[idx],
            np.log1p(np.maximum(0, s.distance[idx])),
            np.where(has_ball, s.yardline[idx], 100 - s.yardline[idx]) / 100.0,
            np.where(g.neutral[game], 0.0, side),
            side * g.home_logit[game],
            np.where(period <= 2, side * g.receiver_home[game], 0.0),
            own if timeouts is None else timeouts,
            theirs if opponent_timeouts is None else opponent_timeouts,
            era1,
            era2,
        ]
    )


class Call(NamedTuple):
    """A charged timeout, and the situation it was called in."""

    game: int
    """Index into `Built.games`."""
    snap: int
    """Index into `Built.snaps` of the snap it was called before."""
    game_id: str
    season: int
    played_on: date | None
    caller: str
    caller_home: bool
    coach: str | None
    status: Status
    period: int
    clock: int
    caller_on_offense: bool
    caller_timeouts: int
    """Before this one was spent: 1 to 3."""
    opponent_timeouts: int
    clock_running: bool
    next_play_type: str | None
    next_play_past_flags: str | None
    """The next play that isn't a timeout or a pre-snap penalty: what the
    team ran once the flags were sorted out."""
    state: GameState


class TeamGame(NamedTuple):
    """One team in one game: who coached it, and whether its timeouts read."""

    game_id: str
    team: str
    season: int
    coach: str | None
    readable: bool
    pregame: float | None
    """The team's pregame win probability (cassandra's replay), if known."""


class Built(NamedTuple):
    snaps: Snaps
    games: Games
    game_info: list[Game]
    calls: list[Call]
    team_games: list[TeamGame]


def build(
    seasons: Iterable[int],
    load: Callable[[int], list[GamePlays]],
    load_end: Callable[[int], dict[tuple[str, int], EndOfPlay]],
    names: NameMap,
    pregame: dict[str, Pregame],
    coaches: Coaches,
) -> Built:
    cols: dict[str, list] = {name: [] for name in Snaps._fields}
    game_cols: dict[str, list] = {name: [] for name in Games._fields}
    game_info: list[Game] = []
    calls: list[Call] = []
    team_games: list[TeamGame] = []
    for season in seasons:
        end_of_play = load_end(season)
        for plays in load(season):
            home_won = _home_won(plays.plays)
            if home_won is None:
                continue
            called = timeouts(plays, names)
            snapped = list(snaps(plays, called))
            if not snapped:
                continue
            states = [snap.state for snap in snapped]
            pre = pregame.get(plays.game_id)
            wallclocks = [p.wallclock for p in plays.plays if p.wallclock]
            played_on = (
                min(wallclocks).date()
                if wallclocks
                else (pre.played_on if pre else None)
            )
            g = len(game_info)
            game_info.append(
                Game(
                    plays.game_id,
                    season,
                    plays.home_team_id,
                    plays.away_team_id,
                    played_on,
                )
            )
            receiver = next((s.offense_is_home for s in states if s.period == 3), None)
            game_cols["home_logit"].append(
                _logit(pre.home_win_probability) if pre else math.nan
            )
            game_cols["neutral"].append(bool(pre and pre.neutral_site))
            game_cols["receiver_home"].append(
                0.0 if receiver is None else (1.0 if receiver else -1.0)
            )
            game_cols["season"].append(season)

            bad_game = unreadable(plays, names)
            first = len(cols["game"])
            _snap_rows(plays, snapped, end_of_play, g, home_won, cols)
            cols["readable"].extend([not bad_game] * len(snapped))
            calls.extend(_calls(plays, g, first, called, states, played_on, coaches))

            over = {
                c.caller
                for c in called
                if c.status is Status.OVER_LIMIT and c.caller is not None
            }
            for team in (plays.home_team_id, plays.away_team_id):
                home = team == plays.home_team_id
                team_games.append(
                    TeamGame(
                        game_id=plays.game_id,
                        team=team,
                        season=season,
                        coach=coaches.head_coach(team, season, played_on),
                        readable=not bad_game and team not in over,
                        pregame=None
                        if pre is None
                        else (
                            pre.home_win_probability
                            if home
                            else 1 - pre.home_win_probability
                        ),
                    )
                )
    return Built(
        snaps=Snaps(**{k: np.array(v) for k, v in cols.items()}),
        games=Games(**{k: np.array(v) for k, v in game_cols.items()}),
        game_info=game_info,
        calls=calls,
        team_games=team_games,
    )


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _home_won(plays: Sequence[Play]) -> bool | None:
    home = away = None
    for play in plays:
        if play.home_score is not None:
            home = play.home_score
        if play.away_score is not None:
            away = play.away_score
    if home is None or away is None or home == away:
        return None
    return home > away


def _snap_rows(plays, snapped, end_of_play, g, home_won, cols) -> None:
    rows = plays.plays
    index_of = {p.play_number: i for i, p in enumerate(rows)}
    for n, snap in enumerate(snapped):
        state = snap.state
        position = index_of[state.play_number]
        previous = _previous_snap_play(rows, position)
        following = snapped[n + 1].state if n + 1 < len(snapped) else None
        last_of_half = following is None or half_of(following.period) != half_of(
            state.period
        )
        play = rows[position]
        ran_out = (
            last_of_half
            and state.period in (2, 4)
            and clock_running(play, state.period)
            and state.clock_seconds <= PLAY_SECONDS * 5
        )
        end = end_of_play.get((plays.game_id, state.play_number)) if ran_out else None
        if end is None or None in end:
            ran_out = False
            end = EndOfPlay(None, 1, 10, 50)
        cols["game"].append(g)
        cols["period"].append(state.period)
        cols["clock"].append(state.clock_seconds)
        cols["offense_home"].append(state.offense_is_home)
        cols["home_lead"].append(state.home_score - state.away_score)
        cols["down"].append(state.down)
        cols["distance"].append(state.distance)
        cols["yardline"].append(state.yardline)
        cols["home_timeouts"].append(
            snap.offense_timeouts if state.offense_is_home else snap.defense_timeouts
        )
        cols["away_timeouts"].append(
            snap.defense_timeouts if state.offense_is_home else snap.offense_timeouts
        )
        cols["running_before"].append(
            previous is not None
            and previous.offense_team_id == play.offense_team_id
            and clock_running(previous, state.period)
        )
        cols["ran_out"].append(ran_out)
        cols["play"].append(play_kind(play.play_type))
        cols["end_offense_home"].append(end.offense_team_id == plays.home_team_id)
        cols["end_down"].append(end.down)
        cols["end_distance"].append(end.distance)
        cols["end_yardline"].append(end.yardline)
        cols["home_won"].append(home_won)


def _previous_snap_play(rows: Sequence[Play], position: int) -> Play | None:
    """The last row before `position` that isn't a timeout."""
    position -= 1
    while position >= 0 and rows[position].play_type == "Timeout":
        position -= 1
    return rows[position] if position >= 0 else None


def _calls(
    plays: GamePlays,
    g: int,
    first: int,
    called: Sequence[Called],
    states: Sequence[GameState],
    played_on: date | None,
    coaches: Coaches,
) -> list[Call]:
    index_of = {p.play_number: i for i, p in enumerate(plays.plays)}
    positions = [index_of[s.play_number] for s in states]
    spent = [c for c in called if c.status in SPENT and c.caller is not None]
    out = []
    for c in spent:
        assert c.caller is not None
        n = next((i for i, p in enumerate(positions) if p > c.index), None)
        if n is None:
            continue
        state = states[n]
        if half_of(state.period) != half_of(c.period) or state.is_overtime:
            continue
        half = half_of(c.period)
        opponent = (
            plays.away_team_id if c.caller == plays.home_team_id else plays.home_team_id
        )

        def used(team: str) -> int:
            return sum(
                1
                for o in spent
                if o.caller == team and half_of(o.period) == half and o.index < c.index
            )

        offense = plays.home_team_id if state.offense_is_home else plays.away_team_id
        out.append(
            Call(
                game=g,
                snap=first + n,
                game_id=c.game_id,
                season=c.season,
                played_on=played_on,
                caller=c.caller,
                caller_home=c.caller == plays.home_team_id,
                coach=coaches.head_coach(c.caller, c.season, played_on),
                status=c.status,
                period=c.period,
                clock=c.clock_seconds
                if c.clock_seconds is not None
                else state.clock_seconds,
                caller_on_offense=offense == c.caller,
                caller_timeouts=min(
                    TIMEOUTS_PER_HALF, max(1, TIMEOUTS_PER_HALF - used(c.caller))
                ),
                opponent_timeouts=max(0, TIMEOUTS_PER_HALF - used(opponent)),
                clock_running=clock_running(c.before, c.period),
                next_play_type=c.after.play_type if c.after else None,
                next_play_past_flags=_next_play_past_flags(plays.plays, c.index),
                state=state,
            )
        )
    return out


def _next_play_past_flags(rows: Sequence[Play], position: int) -> str | None:
    """The type of the first row after `position` that's neither a timeout
    nor a penalty."""
    position += 1
    while position < len(rows) and rows[position].play_type in ("Timeout", "Penalty"):
        position += 1
    return rows[position].play_type if position < len(rows) else None
