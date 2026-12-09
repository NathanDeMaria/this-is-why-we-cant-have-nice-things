from datetime import date

from lucky_ones.state import GameState

from .classify import Kind, kind_of
from .dataset import Call
from .ledger import Status
from .value import CLOCK_FLOOR


def _call(
    *,
    on_offense: bool = True,
    running: bool = False,
    next_type: str = "Rush",
    past_flags: str | None = None,
    down: int = 2,
    distance: int = 7,
    yardline: int = 50,
) -> Call:
    state = GameState(
        game_id="g",
        play_id="p",
        play_number=10,
        period=2,
        clock_seconds=400,
        seconds_remaining=2200,
        is_overtime=False,
        home_score=7,
        away_score=3,
        offense_is_home=True,
        down=down,
        distance=distance,
        yardline=yardline,
    )
    return Call(
        game=0,
        snap=0,
        game_id="g",
        season=2020,
        played_on=date(2020, 10, 1),
        caller="1",
        caller_home=True,
        coach="A Coach",
        status=Status.CHARGED,
        period=2,
        clock=400,
        caller_on_offense=on_offense,
        caller_timeouts=3,
        opponent_timeouts=3,
        clock_running=running,
        next_play_type=next_type,
        next_play_past_flags=past_flags or next_type,
        state=state,
    )


# The swing a snap needs to be high leverage, for these tests.
HIGH = 0.05


def test_a_running_clock_worth_stopping_is_clock_management() -> None:
    assert kind_of(_call(running=True), CLOCK_FLOOR, 0.0, HIGH) is Kind.CLOCK


def test_a_running_clock_worth_nothing_is_not() -> None:
    assert kind_of(_call(running=True), 0.0, 0.0, HIGH) is Kind.OFFENSE_NOT_READY


def test_the_defense_before_a_field_goal_is_icing() -> None:
    call = _call(on_offense=False, next_type="Field Goal Good", down=4)
    assert kind_of(call, 0.0, HIGH, HIGH) is Kind.ICING


def test_a_big_swing_is_high_leverage_whatever_the_down() -> None:
    assert kind_of(_call(down=3), 0.0, HIGH, HIGH) is Kind.HIGH_LEVERAGE
    assert kind_of(_call(down=1, on_offense=False), 0.0, HIGH, HIGH) is (
        Kind.HIGH_LEVERAGE
    )


def test_a_fourth_down_that_swings_little_is_not() -> None:
    call = _call(down=4, next_type="Punt")
    assert kind_of(call, 0.0, 0.0, HIGH) is Kind.OFFENSE_NOT_READY


def test_the_offense_stopping_before_a_short_fourth_and_punting_drew_for_offsides() -> (
    None
):
    call = _call(down=4, distance=2, next_type="Punt")
    assert kind_of(call, 0.0, 0.0, HIGH) is Kind.DRAW_OFFSIDES


def test_a_delay_of_game_between_the_timeout_and_the_punt_still_counts() -> None:
    call = _call(down=4, distance=1, next_type="Penalty", past_flags="Punt")
    assert kind_of(call, 0.0, 0.0, HIGH) is Kind.DRAW_OFFSIDES


def test_not_a_hard_count_if_they_went_for_it_or_it_was_long_or_the_defense() -> None:
    assert kind_of(_call(down=4, distance=2), 0.0, 0.0, HIGH) is not (
        Kind.DRAW_OFFSIDES
    )
    assert kind_of(_call(down=4, distance=5, next_type="Punt"), 0.0, 0.0, HIGH) is (
        Kind.OFFENSE_NOT_READY
    )
    call = _call(down=4, distance=2, next_type="Punt", on_offense=False)
    assert kind_of(call, 0.0, 0.0, HIGH) is Kind.DEFENSE_NOT_READY


def test_whatever_is_left_is_not_ready_by_side() -> None:
    assert kind_of(_call(on_offense=True), 0.0, 0.0, HIGH) is Kind.OFFENSE_NOT_READY
    assert kind_of(_call(on_offense=False), 0.0, 0.0, HIGH) is Kind.DEFENSE_NOT_READY
