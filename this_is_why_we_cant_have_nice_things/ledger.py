"""
Charged timeouts: which `Timeout` rows a team actually spent, who spent them,
and how many each side had left at every snap.

ESPN writes every stoppage as a play of type `Timeout` with text like

    Timeout Western Michigan, clock 09:11

and nothing else -- no count of what's left. Three things make that harder
than it looks:

- **The id on the row isn't the caller in every season.** From 2024 it is;
  in 2016 it's the team with the ball, the caller only 57% of the time. The
  caller is the team the *text* names, and the text's spelling varies by era
  ("NO DAKOTA ST", "Miami (OH)"). `NameMap` learns which id each spelling
  is from the games it appears in: the caller's id is the one present in
  every one of them.
- **Not every row is a team's timeout.** From 2024 the feed also writes TV
  timeouts and the new two-minute timeout as team timeouts -- 138 of 473
  team-halves in one 2026 week "used" more than the three they get. Those
  fall at dead balls (after a score, a kick, a turnover, a change of
  possession) or at exactly 2:00 of the 2nd or 4th quarter. A blank or
  "Official" team name is an official's timeout.
- **Duplicates.** The same team at the same clock twice.
- **Games with no timeouts at all.** From 2021 some stats crews stopped
  logging timeouts: 10% of games in 2021, 19% in 2023, 22% in 2024, back to
  0.5% in 2026 (0.3-1.3% before 2021). Buffalo's home games went from 6.1
  a game to 1.0. Those games can't say who had what left, so `unreadable`
  says so; leaving them in read as a fall in timeouts 2021-24 and as teams
  finishing close games with timeouts unused (a trailing team at 2:00
  ending with none left: 62-66% every year 2014-20, 32% in 2023).

`Status` says which of these a row is; only `CHARGED` rows count against a
team's three per half. Overtime is left out of everything.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from enum import StrEnum
from typing import NamedTuple

from lucky_ones import GamePlays
from lucky_ones.plays import Play
from lucky_ones.state import GameState, iter_states

TIMEOUTS_PER_HALF = 3
REGULATION_PERIODS = 4

# The two-minute timeout arrived in 2024 and is written as a team's.
TWO_MINUTE_TIMEOUT_SEASON = 2024
TWO_MINUTES = 120

# When TV timeouts started arriving as team timeouts at dead balls. Before
# it, a timeout after a punt or a score is a team's and stays in.
TV_TIMEOUT_SEASON = 2021

# What the team id on a timeout row means; see `_row_is_caller`.
MIXED_SEASON = 2025
ROW_IS_CALLER_SEASON = 2026

# Seasons whose text sometimes writes every timeout to the home team.
HOME_NAME_GLITCH_SEASONS = (2024, 2025)
MIN_TIMEOUTS_FOR_GLITCH = 4

_TIMEOUT_TEXT = re.compile(
    r"^\s*timeout\s*(?P<team>[^,]*?)\s*(?:,\s*clock\s+(?P<clock>\d{1,2}:\d{2}).*)?$",
    re.IGNORECASE | re.DOTALL,
)

# A row before the timeout that leaves the ball dead with a TV break due: a
# kick, a score, a change of possession, the end of a period.
_DEAD_BALL_BEFORE = (
    "kickoff",
    "punt",
    "field goal",
    "end ",
    "end of",
    "coin toss",
    "safety",
    "interception",
    "fumble recovery (opponent)",
    "fumble return",
    "two point",
    "2pt",
    "extra point",
)


class Status(StrEnum):
    CHARGED = "charged"
    UNPARSED = "unparsed"
    OFFICIAL = "official"
    UNRESOLVED = "unresolved"
    TWO_MINUTE = "two_minute"
    DEAD_BALL = "dead_ball"
    DUPLICATE = "duplicate"
    OVERTIME = "overtime"
    OVER_LIMIT = "over_limit"


# What counts against a team's three: an over-limit half did spend its
# timeouts, the ledger just can't say which rows were them.
SPENT = (Status.CHARGED, Status.OVER_LIMIT)


def is_timeout(play: Play) -> bool:
    return play.play_type == "Timeout"


def named_team(text: str | None) -> str | None:
    """
    The team a timeout row names, normalised, "" for an official's, or None
    if the text isn't a timeout's.
    """
    match = _TIMEOUT_TEXT.match(text or "")
    if match is None:
        return None
    name = normalise(match["team"])
    if name.startswith("official"):
        return ""
    return name


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def team_ids(game: GamePlays) -> tuple[str, str]:
    return game.home_team_id, game.away_team_id


class NameMap:
    """
    Which team id each spelling in timeout text belongs to.

    Within a season a name appears in the dozen or so games its team played,
    and its team's id is the one id present in all of them; the opponents
    change. Where a season can't settle it -- a name seen in one game, or
    only against the same opponent -- every season's games together usually
    can.
    """

    def __init__(self, games: Iterable[GamePlays]) -> None:
        by_season: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
        seen_season: Counter[tuple[int, str]] = Counter()
        overall: dict[str, Counter[str]] = defaultdict(Counter)
        seen_overall: Counter[str] = Counter()
        for game in games:
            names = {
                name
                for play in game.plays
                if is_timeout(play) and (name := named_team(play.text))
            }
            for name in names:
                seen_season[(game.season, name)] += 1
                seen_overall[name] += 1
                for team in team_ids(game):
                    by_season[(game.season, name)][team] += 1
                    overall[name][team] += 1
        self._season = {
            key: team
            for key, counts in by_season.items()
            if (team := _in_every_game(counts, seen_season[key]))
        }
        self._overall = {
            name: team
            for name, counts in overall.items()
            if (team := _in_every_game(counts, seen_overall[name]))
        }

    def caller(self, game: GamePlays, name: str) -> str | None:
        """The id `name` means in `game`, if it's one of the two teams."""
        team = self._season.get((game.season, name)) or self._overall.get(name)
        return team if team in team_ids(game) else None


def _in_every_game(counts: Counter[str], games: int) -> str | None:
    ranked = counts.most_common(2)
    if not ranked or ranked[0][1] != games:
        return None
    if len(ranked) > 1 and ranked[1][1] == games:
        return None
    return ranked[0][0]


def half_of(period: int) -> int:
    return 1 if period <= 2 else 2


class Called(NamedTuple):
    """One `Timeout` row, with what it was and the situation around it."""

    game_id: str
    season: int
    index: int
    """Position of the row in `game.plays`."""
    period: int
    clock_seconds: int | None
    name: str | None
    caller: str | None
    status: Status
    before: Play | None
    """The last row before this one that isn't a timeout."""
    after: Play | None
    """The first row after this one that isn't a timeout."""


def _neighbour(plays: Sequence[Play], index: int, step: int) -> Play | None:
    index += step
    while 0 <= index < len(plays):
        if not is_timeout(plays[index]):
            return plays[index]
        index += step
    return None


def _dead_ball(before: Play | None, after: Play | None) -> bool:
    if before is None or after is None:
        return True
    if before.scoring_play or before.is_turnover:
        return True
    before_type = (before.play_type or "").lower()
    if any(marker in before_type for marker in _DEAD_BALL_BEFORE):
        return True
    after_type = (after.play_type or "").lower()
    if "kickoff" in after_type or after_type.startswith("end"):
        return True
    return (
        before.offense_team_id is not None
        and after.offense_team_id is not None
        and before.offense_team_id != after.offense_team_id
    )


def _row_is_caller(game: GamePlays) -> bool:
    """
    Whether the team id on `game`'s timeout rows is the team that called
    them. Through 2024 it's the team with the ball (99.5% of rows agree with
    the next snap's offense); from 2026 it's the caller (100% agree with the
    text). 2025 switched partway, so there it's decided per game: a row whose
    id isn't the team on offense either side of it can only be the caller.
    """
    if game.season >= ROW_IS_CALLER_SEASON:
        return True
    if game.season < MIXED_SEASON:
        return False
    for index, play in enumerate(game.plays):
        if not is_timeout(play) or play.offense_team_id not in team_ids(game):
            continue
        before = _neighbour(game.plays, index, -1)
        after = _neighbour(game.plays, index, +1)
        if (
            before is not None
            and after is not None
            and before.offense_team_id == after.offense_team_id
            and play.offense_team_id != after.offense_team_id
        ):
            return True
    return False


def _names_only_home(game: GamePlays, names: NameMap) -> bool:
    """
    The 2024-25 glitch: every timeout in the game written to the home team.
    One team really calling all of a game's 4+ timeouts happens in about 3%
    of games; in 2024 the text says so in 24%.
    """
    if game.season not in HOME_NAME_GLITCH_SEASONS:
        return False
    callers = [
        names.caller(game, name)
        for play in game.plays
        if is_timeout(play)
        and play.period is not None
        and play.period <= REGULATION_PERIODS
        and (name := named_team(play.text))
    ]
    return len(callers) >= MIN_TIMEOUTS_FOR_GLITCH and set(callers) == {
        game.home_team_id
    }


def unreadable(game: GamePlays, names: NameMap) -> bool:
    """
    Whether nothing in `game` says who called its timeouts: none were
    logged, or (2024-25) every one was written to the home team.
    """
    if not any(is_timeout(play) for play in game.plays):
        return True
    return not _row_is_caller(game) and _names_only_home(game, names)


def timeouts(game: GamePlays, names: NameMap) -> list[Called]:
    """Every `Timeout` row of `game`, in order, each with its `Status`."""
    row_is_caller = _row_is_caller(game)
    glitch = unreadable(game, names)
    called: list[Called] = []
    charged_at: set[tuple[str, int, int | None]] = set()
    for index, play in enumerate(game.plays):
        if not is_timeout(play) or play.period is None:
            continue
        name = named_team(play.text)
        if glitch:
            caller = None
        elif row_is_caller:
            caller = (
                play.offense_team_id if play.offense_team_id in team_ids(game) else None
            )
        else:
            caller = names.caller(game, name) if name else None
        before = _neighbour(game.plays, index, -1)
        after = _neighbour(game.plays, index, +1)
        status = _status(game, play, name, caller, before, after, charged_at)
        if status is Status.CHARGED and caller is not None:
            charged_at.add((caller, play.period, play.clock_seconds))
        called.append(
            Called(
                game_id=game.game_id,
                season=game.season,
                index=index,
                period=play.period,
                clock_seconds=play.clock_seconds,
                name=name,
                caller=caller,
                status=status,
                before=before,
                after=after,
            )
        )
    return _over_limit(called)


def _over_limit(called: list[Called]) -> list[Called]:
    """
    A team-half the ledger has spending more than three can't be read: at
    least one of its rows isn't a team's timeout, and nothing says which.
    All of that half's charged rows become `OVER_LIMIT`.
    """
    spent = Counter(
        (c.caller, half_of(c.period)) for c in called if c.status is Status.CHARGED
    )
    return [
        c._replace(status=Status.OVER_LIMIT)
        if c.status is Status.CHARGED
        and spent[(c.caller, half_of(c.period))] > TIMEOUTS_PER_HALF
        else c
        for c in called
    ]


def _status(
    game: GamePlays,
    play: Play,
    name: str | None,
    caller: str | None,
    before: Play | None,
    after: Play | None,
    charged_at: set[tuple[str, int, int | None]],
) -> Status:
    assert play.period is not None
    if play.period > REGULATION_PERIODS:
        return Status.OVERTIME
    if name is None:
        return Status.UNPARSED
    if name == "":
        return Status.OFFICIAL
    if caller is None:
        return Status.UNRESOLVED
    if (
        game.season >= TWO_MINUTE_TIMEOUT_SEASON
        and play.period in (2, 4)
        and play.clock_seconds == TWO_MINUTES
    ):
        return Status.TWO_MINUTE
    if game.season >= TV_TIMEOUT_SEASON and _dead_ball(before, after):
        return Status.DEAD_BALL
    if (caller, play.period, play.clock_seconds) in charged_at:
        return Status.DUPLICATE
    return Status.CHARGED


class Snap(NamedTuple):
    """A scrimmage snap, with each side's timeouts left before it."""

    state: GameState
    offense_timeouts: int
    defense_timeouts: int


def snaps(game: GamePlays, called: Sequence[Called]) -> Iterator[Snap]:
    """
    Every regulation snap of `game` with the timeouts each side had left,
    counting only `CHARGED` timeouts before it in the same half. A ledger
    that has a team over three reads as zero left, not negative.
    """
    charged = sorted(
        (c.index, c.caller, half_of(c.period))
        for c in called
        if c.status in SPENT and c.caller is not None
    )
    index_of = {play.play_number: i for i, play in enumerate(game.plays)}
    used: Counter[tuple[str, int]] = Counter()
    pointer = 0
    for state in iter_states(game):
        if state.is_overtime:
            continue
        position = index_of[state.play_number]
        while pointer < len(charged) and charged[pointer][0] < position:
            _, caller, half = charged[pointer]
            used[(caller, half)] += 1
            pointer += 1
        offense = game.home_team_id if state.offense_is_home else game.away_team_id
        defense = game.away_team_id if state.offense_is_home else game.home_team_id
        half = half_of(state.period)
        yield Snap(
            state=state,
            offense_timeouts=max(0, TIMEOUTS_PER_HALF - used[(offense, half)]),
            defense_timeouts=max(0, TIMEOUTS_PER_HALF - used[(defense, half)]),
        )
