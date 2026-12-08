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
        state=state,
    )


def test_a_running_clock_worth_stopping_is_clock_management() -> None:
    assert kind_of(_call(running=True), CLOCK_FLOOR) is Kind.CLOCK


def test_a_running_clock_worth_nothing_is_not() -> None:
    assert kind_of(_call(running=True), 0.0) is Kind.OFFENSE_NOT_READY


def test_the_defense_before_a_field_goal_is_icing() -> None:
    call = _call(on_offense=False, next_type="Field Goal Good", down=4)
    assert kind_of(call, 0.0) is Kind.ICING


def test_fourth_down_and_third_and_goal_are_key_plays() -> None:
    assert kind_of(_call(down=4), 0.0) is Kind.KEY_PLAY
    assert kind_of(_call(down=3, distance=3, yardline=97), 0.0) is Kind.KEY_PLAY
    assert kind_of(_call(down=3, distance=3, yardline=80), 0.0) is not Kind.KEY_PLAY


def test_whatever_is_left_is_not_ready_by_side() -> None:
    assert kind_of(_call(on_offense=True), 0.0) is Kind.OFFENSE_NOT_READY
    assert kind_of(_call(on_offense=False), 0.0) is Kind.DEFENSE_NOT_READY
