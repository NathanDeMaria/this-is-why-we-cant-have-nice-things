"""
How much the next play could swing the game: what makes a timeout "high
leverage".

For every snap, the offense's win probability if the play works minus if it
doesn't, priced by the clock win probability model:

| play run   | works                                  | doesn't                              |
|------------|----------------------------------------|--------------------------------------|
| scrimmage  | a first down at the line to gain, or a | no gain: the next down from the same |
|            | touchdown if the line is the goal line | spot; on 4th down, the other team's  |
|            |                                        | ball there                           |
| field goal | three points                           | the other team's ball at the spot of |
|            |                                        | the snap, or its 20                  |
| punt       | (no leverage)                          |                                      |

After a score the other team has the ball at its 25, the college
touchback. The clock isn't moved: both outcomes share it, and the swing is
about the down, not the seconds.

The play is the one actually run, so a timeout before a 4th down that ends
in a punt isn't high leverage, and one before a 4th-and-1 attempt is. A
timeout is high leverage when its next snap's swing is in the top
`HIGH_LEVERAGE_SHARE` of all regulation snaps.
"""

import numpy as np

from .dataset import FIELD_GOAL, PUNT, Games, Snaps, wp_features

HIGH_LEVERAGE_SHARE = 0.10

TOUCHDOWN = 7
FIELD_GOAL_POINTS = 3
TOUCHBACK = 25
MISSED_FIELD_GOAL_FLOOR = 20


def _offense_wp(model, s: Snaps, g: Games, rows, had_ball_home, **state) -> np.ndarray:
    """Win probability of the team that had the ball at `rows` (home where
    `had_ball_home`), in a counterfactual `state` that may have handed the
    ball over."""
    after = s.take(rows, **state)
    p = model.predict(wp_features(after, g), g.season[after.game])
    return np.where(after.offense_home == had_ball_home, p, 1 - p)


def leverage(model, s: Snaps, g: Games) -> np.ndarray:
    """The swing in the offense's win probability on each snap's play."""
    out = np.zeros(len(s))
    rows = np.flatnonzero(s.play != PUNT)
    n = len(rows)
    offense_home = s.offense_home[rows]
    toward_home = np.where(offense_home, 1, -1)
    yardline, distance, down = s.yardline[rows], s.distance[rows], s.down[rows]
    kick = s.play[rows] == FIELD_GOAL
    line_to_gain = yardline + np.maximum(distance, 1)
    touchdown = ~kick & (line_to_gain >= 100)
    points = np.where(kick, FIELD_GOAL_POINTS, np.where(touchdown, TOUCHDOWN, 0))
    scored = points > 0
    gained = np.minimum(line_to_gain, 99)
    works = _offense_wp(
        model,
        s,
        g,
        rows,
        offense_home,
        offense_home=np.where(scored, ~offense_home, offense_home),
        home_lead=s.home_lead[rows] + toward_home * points,
        down=np.ones(n, dtype=int),
        distance=np.where(scored, 10, np.minimum(10, 100 - gained)),
        yardline=np.where(scored, TOUCHBACK, gained),
    )
    turned_over = kick | (down == 4)
    their_spot = np.where(
        kick,
        np.maximum(MISSED_FIELD_GOAL_FLOOR, 100 - yardline),
        np.clip(100 - yardline, 1, 99),
    )
    spot = np.where(turned_over, their_spot, yardline)
    fails = _offense_wp(
        model,
        s,
        g,
        rows,
        offense_home,
        offense_home=np.where(turned_over, ~offense_home, offense_home),
        down=np.where(turned_over, 1, np.minimum(down + 1, 4)),
        distance=np.where(turned_over, np.minimum(10, 100 - spot), distance),
        yardline=spot,
    )
    out[rows] = np.abs(works - fails)
    return out


def threshold(swing: np.ndarray) -> float:
    """The swing a snap needs to be in the top `HIGH_LEVERAGE_SHARE`."""
    return float(np.quantile(swing, 1 - HIGH_LEVERAGE_SHARE))
