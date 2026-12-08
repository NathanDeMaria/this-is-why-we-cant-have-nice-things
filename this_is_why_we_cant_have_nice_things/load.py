"""
Games, read from a local copy of endgame's processed play tree.

    aws s3 sync s3://<bucket>/processed/plays/league=ncaafb/season=2014 \
        data/plays/season=2014

`data/plays` is the root. lucky-ones does the rest: the plays come back as
its `ArrowPlay` tuples, in play order, grouped into games with the home side
inferred from the scoring -- the same `GamePlays` its win probability and
expected points fits read.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import pyarrow.dataset as ds
from lucky_ones import GamePlays, group_by_game
from lucky_ones.arrow import sort_plays, table_to_plays

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data" / "plays"

# 2014 is where the feed becomes legible -- lucky-ones'
# `points.FIRST_LEGIBLE_SEASON` -- and where its expected points fit starts.
FIRST_SEASON = 2014


def load_season(season: int, root: Path = DEFAULT_ROOT) -> list[GamePlays]:
    """Every ncaafb game of `season` in the local tree, plays in order."""
    dataset = ds.dataset(root, format="parquet")
    table = dataset.to_table(
        filter=(ds.field("league") == "ncaafb") & (ds.field("season") == season)
    )
    return group_by_game(sort_plays(table_to_plays(table)))


class EndOfPlay(NamedTuple):
    offense_team_id: str | None
    down: int | None
    distance: int | None
    yardline: int | None


def load_end_of_play(
    season: int, root: Path = DEFAULT_ROOT
) -> dict[tuple[str, int], EndOfPlay]:
    """
    The situation after each play -- endgame keeps it, lucky-ones doesn't
    read it. Wanted for the last play of a half that ran the clock out:
    what a timeout after it would have left the team to snap from.
    """
    dataset = ds.dataset(root, format="parquet")
    table = dataset.to_table(
        columns=[
            "game_id",
            "play_number",
            "end_offense_team_id",
            "end_down",
            "end_distance",
            "end_yardline",
        ],
        filter=(ds.field("league") == "ncaafb") & (ds.field("season") == season),
    )
    return {
        (row["game_id"], row["play_number"]): EndOfPlay(
            row["end_offense_team_id"],
            row["end_down"],
            row["end_distance"],
            row["end_yardline"],
        )
        for row in table.to_pylist()
    }


def load_seasons(
    seasons: Iterable[int], root: Path = DEFAULT_ROOT
) -> dict[int, list[GamePlays]]:
    return {season: load_season(season, root) for season in seasons}
