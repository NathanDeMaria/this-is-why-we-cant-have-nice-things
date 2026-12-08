from collections import Counter

from .ledger import _in_every_game, named_team


def test_the_team_is_read_out_of_every_era_of_text() -> None:
    assert named_team("Timeout Western Michigan, clock 09:11") == "westernmichigan"
    assert named_team("Timeout CLEMSON") == "clemson"
    assert named_team("Timeout NO DAKOTA ST, clock 07:07") == "nodakotast"
    assert (
        named_team("Timeout NORTH CAROLINA, clock 01:14 Nick Weiler 41 yd FG GOOD")
        == "northcarolina"
    )
    assert named_team("Timeout Miami (OH), clock 06:46") == "miamioh"


def test_an_officials_timeout_names_nobody() -> None:
    assert named_team("Timeout , clock 02:00") == ""
    assert named_team("Timeout Official clock 06:07") == ""


def test_a_row_that_isnt_a_timeouts_text_is_none() -> None:
    assert named_team("Max Johnson sacked for a loss of 9 yards") is None
    assert named_team("Official Timeout, clock 14:57") is None


def test_a_name_belongs_to_the_one_team_in_every_game_it_appears_in() -> None:
    # Seen in three games; its team was in all three, opponents changed.
    assert _in_every_game(Counter({"2449": 3, "2287": 1, "2460": 1}), 3) == "2449"


def test_a_name_seen_only_against_one_opponent_is_left_unresolved() -> None:
    assert _in_every_game(Counter({"2449": 2, "2287": 2}), 2) is None
    assert _in_every_game(Counter({"2449": 1, "2287": 1}), 1) is None
