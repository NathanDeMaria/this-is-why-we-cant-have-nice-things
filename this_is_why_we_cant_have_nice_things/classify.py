"""
What kind of timeout each one was.

We can't see intent; we can see the situation. The question that splits the
kinds is whether the clock was running and stopping it was worth something:

| kind              | test, in order                                          |
|-------------------|---------------------------------------------------------|
| clock             | clock running, and the seconds it stopped were worth at |
|                   | least `CLOCK_FLOOR` of win probability to the caller    |
| icing             | the defense called it and the next play is a field goal |
| key_play          | the next snap is a 4th down, a two-point try, or 3rd    |
|                   | and goal inside the 5                                   |
| offense_not_ready | anything else the offense called                        |
| defense_not_ready | anything else the defense called                        |

"Not ready" is what's left once the clock, a kick and a big down are ruled
out: the play clock running down, a personnel mix-up, a look the defense
wasn't set for. Those are the `BAD` ones, and their cost is `value` --
what the timeout would have been worth later, judged when it was called.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import NamedTuple

from .dataset import Call
from .value import CLOCK_FLOOR


class Kind(StrEnum):
    CLOCK = "clock"
    ICING = "icing"
    KEY_PLAY = "key_play"
    OFFENSE_NOT_READY = "offense_not_ready"
    DEFENSE_NOT_READY = "defense_not_ready"


BAD = (Kind.OFFENSE_NOT_READY, Kind.DEFENSE_NOT_READY)


class Valued(NamedTuple):
    call: Call
    kind: Kind
    value: float
    """What the timeout would have been worth to its caller later."""
    clock_value: float
    """What the seconds it stopped were worth; 0 if the clock wasn't running."""


def kind_of(call: Call, clock_value: float) -> Kind:
    state = call.state
    next_type = (call.next_play_type or "").lower()
    if call.clock_running and clock_value >= CLOCK_FLOOR:
        return Kind.CLOCK
    if not call.caller_on_offense and "field goal" in next_type:
        return Kind.ICING
    goal_to_go = state.yardline >= 95 and state.distance >= 100 - state.yardline
    if (
        state.down == 4
        or "two point" in next_type
        or "2pt" in next_type
        or (state.down == 3 and goal_to_go)
    ):
        return Kind.KEY_PLAY
    return Kind.OFFENSE_NOT_READY if call.caller_on_offense else Kind.DEFENSE_NOT_READY


def classify(
    calls: Sequence[Call], values: Sequence[float], clock_values: Sequence[float]
) -> list[Valued]:
    return [
        Valued(c, kind_of(c, float(cv)), float(v), float(cv))
        for c, v, cv in zip(calls, values, clock_values, strict=True)
    ]
