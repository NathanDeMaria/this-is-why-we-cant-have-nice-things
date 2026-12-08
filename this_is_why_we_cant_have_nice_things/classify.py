"""
What kind of timeout each one was.

We can't see intent; we can see the situation. In order:

| kind              | test                                                    |
|-------------------|---------------------------------------------------------|
| clock             | clock running, last 5 minutes of a half, and the        |
|                   | seconds it stopped were worth at least `CLOCK_FLOOR` of |
|                   | win probability to the caller                           |
| icing             | the defense called it and the next play is a field goal |
| draw_offsides     | the offense called it before 4th and less than 5, and   |
|                   | punted (past any pre-snap flags): the hard count to     |
|                   | draw the defense offside didn't work                    |
| high_leverage     | the next play's swing in win probability is in the top  |
|                   | 10% of all snaps (`leverage`)                           |
| offense_not_ready | anything else the offense called                        |
| defense_not_ready | anything else the defense called                        |

"Not ready" is what's left once the clock, a kick, a hard count and a big
play are ruled out: the play clock running down, a personnel mix-up, a look
the defense wasn't set for. Those are the `BAD` ones, and their cost is
`value` -- what the timeout would have been worth later, judged when it was
called.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import NamedTuple

from .dataset import Call
from .value import CLOCK_FLOOR


class Kind(StrEnum):
    CLOCK = "clock"
    ICING = "icing"
    DRAW_OFFSIDES = "draw_offsides"
    HIGH_LEVERAGE = "high_leverage"
    OFFENSE_NOT_READY = "offense_not_ready"
    DEFENSE_NOT_READY = "defense_not_ready"


BAD = (Kind.OFFENSE_NOT_READY, Kind.DEFENSE_NOT_READY)

# Short enough that a 4th down is worth faking: a hard count only makes sense
# where the offense could plausibly go for it.
DRAW_OFFSIDES_UNDER = 5


class Valued(NamedTuple):
    call: Call
    kind: Kind
    value: float
    """What the timeout would have been worth to its caller later."""
    clock_value: float
    """What the seconds it stopped were worth; 0 if the clock wasn't running."""
    leverage: float
    """How far the next play could swing the game."""


def kind_of(
    call: Call, clock_value: float, leverage: float, high_leverage: float
) -> Kind:
    if call.clock_running and clock_value >= CLOCK_FLOOR:
        return Kind.CLOCK
    if (
        not call.caller_on_offense
        and "field goal" in (call.next_play_type or "").lower()
    ):
        return Kind.ICING
    if (
        call.caller_on_offense
        and call.state.down == 4
        and call.state.distance < DRAW_OFFSIDES_UNDER
        and "punt" in (call.next_play_past_flags or "").lower()
    ):
        return Kind.DRAW_OFFSIDES
    if leverage >= high_leverage:
        return Kind.HIGH_LEVERAGE
    return Kind.OFFENSE_NOT_READY if call.caller_on_offense else Kind.DEFENSE_NOT_READY


def classify(
    calls: Sequence[Call],
    values: Sequence[float],
    clock_values: Sequence[float],
    leverages: Sequence[float],
    high_leverage: float,
) -> list[Valued]:
    return [
        Valued(
            c,
            kind_of(c, float(cv), float(lv), high_leverage),
            float(v),
            float(cv),
            float(lv),
        )
        for c, v, cv, lv in zip(calls, values, clock_values, leverages, strict=True)
    ]
