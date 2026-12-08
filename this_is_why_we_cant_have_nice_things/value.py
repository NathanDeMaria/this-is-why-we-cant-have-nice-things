"""
What a timeout is worth later, judged when it's called.

A timeout's later use is stopping the clock. So its value is priced in
clock:

1. **What a stopped clock is worth at each snap.** If the play before a
   snap left the clock running, a timeout would have brought that snap
   `OFFENSE_SAVES` or `DEFENSE_SAVES` seconds sooner. The win probability
   model (no timeouts in it) prices those seconds for each team. When the
   clock ran out on the last play of a half, a timeout would have bought one
   more snap, from wherever that play left the ball.
2. **The first time a team needed one and had none.** For each team at each
   snap: the value of the first of those moments later in the same half
   where it had no timeouts left and the seconds were worth at least
   `CLOCK_FLOOR`. That is what one more timeout would have bought it. Zero
   if it never ran out, or never needed the clock stopped when it had.
3. **Expected, not realised.** That realised number is noisy and depends on
   how the game went. Regressed on the situation at the snap -- score,
   clock, field, strength, both sides' timeouts -- its prediction is what
   one more timeout is worth *in a situation like this one*, the way a win
   probability is fit to results and read before them.

A timeout called with `k` left is worth that prediction with `k - 1` left:
the timeout it spent is the "one more" it no longer has.

The regression is fit on readable games only. In a game with no timeouts
logged, or every one written to the home team, both teams read as holding
three all game, never run short, and would teach it that timeouts are worth
less than they are.
"""

from typing import NamedTuple

import numpy as np

from . import wp
from .dataset import (
    PERIOD_SECONDS,
    PLAY_SECONDS,
    TEAM_FEATURES,
    TEAM_MONOTONE,
    Built,
    Call,
    Games,
    Snaps,
    team_features,
    wp_features,
)

# Seconds a timeout saves when the clock is running, measured late in the
# 2nd and 4th quarters of 2026, where the feed has both the snap and the
# end-of-play clock. A trailing offense snaps 18 seconds after the play
# ends, 4 after its own timeout; a leading offense 28, and 2 after the
# defense's timeout.
OFFENSE_SAVES = 14
DEFENSE_SAVES = 26

# Win probability a stopped clock has to be worth to count: half a point.
CLOCK_FLOOR = 0.005

# Stopping the clock is only counted in the last five minutes of a half.
# Earlier, the seconds are worth hundredths of a point and what the model
# says about them is mostly its own steps.
LATE = 300


def half_left(period: np.ndarray, clock: np.ndarray) -> np.ndarray:
    return np.where(period <= 2, 2 - period, 4 - period) * PERIOD_SECONDS + clock


def _p(model, s: Snaps, g: Games, rows: np.ndarray, **kw) -> np.ndarray:
    X = wp_features(s, g, rows=rows, **kw)
    return model.predict(X, g.season[s.game[rows]])


def _second_half_kickoff_home(
    model, s: Snaps, g: Games, rows: np.ndarray
) -> np.ndarray:
    """The home team's win probability as the second half kicks off, with
    the lead it has at `rows`."""
    n = len(rows)
    receiver_home = g.receiver_home[s.game[rows]] > 0
    kick = s.take(
        rows,
        period=np.full(n, 3),
        clock=np.full(n, PERIOD_SECONDS),
        offense_home=receiver_home,
        down=np.ones(n, dtype=int),
        distance=np.full(n, 10),
        yardline=np.full(n, 25),
    )
    p = model.predict(wp_features(kick, g), g.season[kick.game])
    return np.where(receiver_home, p, 1 - p)


def _final_home(s: Snaps, rows: np.ndarray) -> np.ndarray:
    lead = s.home_lead[rows]
    return np.where(lead > 0, 1.0, np.where(lead < 0, 0.0, 0.5))


class Opportunities(NamedTuple):
    home: np.ndarray
    away: np.ndarray
    """What stopping the clock before each snap was worth to each team."""
    ran_out_home: np.ndarray
    ran_out_away: np.ndarray
    """What a timeout after a half's last play was worth to each team."""


def opportunities(model, s: Snaps, g: Games) -> Opportunities:
    n = len(s)
    home, away = np.zeros(n), np.zeros(n)
    rows = np.flatnonzero(s.running_before & (half_left(s.period, s.clock) <= LATE))
    now = _p(model, s, g, rows)
    sooner = {
        saves: _p(
            model,
            s,
            g,
            rows,
            clock=np.minimum(PERIOD_SECONDS, s.clock[rows] + saves),
        )
        for saves in (OFFENSE_SAVES, DEFENSE_SAVES)
    }
    to_offense = sooner[OFFENSE_SAVES] - now
    to_defense = now - sooner[DEFENSE_SAVES]
    offense_home = s.offense_home[rows]
    home[rows] = np.where(offense_home, to_offense, to_defense)
    away[rows] = np.where(offense_home, to_defense, to_offense)

    ran_out_home = np.zeros(n)
    r = np.flatnonzero(s.ran_out)
    if len(r):
        after = s.take(
            r,
            offense_home=s.end_offense_home[r],
            down=np.clip(s.end_down[r], 1, 4),
            distance=s.end_distance[r],
            yardline=np.clip(s.end_yardline[r], 1, 99),
            clock=np.maximum(1, s.clock[r] - PLAY_SECONDS),
        )
        p = model.predict(wp_features(after, g), g.season[after.game])
        one_more = np.where(after.offense_home, p, 1 - p)
        over = np.where(
            s.period[r] == 4,
            _final_home(s, r),
            _second_half_kickoff_home(model, s, g, r),
        )
        ran_out_home[r] = one_more - over
    return Opportunities(home, away, ran_out_home, -ran_out_home)


def first_time_short(s: Snaps, o: Opportunities) -> tuple[np.ndarray, np.ndarray]:
    """
    For each team at each snap: what one more timeout would have bought it
    later in the half -- the first moment it had none left and stopping the
    clock was worth `CLOCK_FLOOR` or more.
    """
    n = len(s)
    y_home, y_away = np.zeros(n), np.zeros(n)
    half = s.game * 2 + (s.period >= 3)
    next_home = next_away = 0.0
    for i in range(n - 1, -1, -1):
        if i == n - 1 or half[i] != half[i + 1]:
            next_home = (
                o.ran_out_home[i]
                if s.ran_out[i]
                and s.home_timeouts[i] == 0
                and o.ran_out_home[i] >= CLOCK_FLOOR
                else 0.0
            )
            next_away = (
                o.ran_out_away[i]
                if s.ran_out[i]
                and s.away_timeouts[i] == 0
                and o.ran_out_away[i] >= CLOCK_FLOOR
                else 0.0
            )
        y_home[i] = next_home
        y_away[i] = next_away
        if s.running_before[i]:
            if s.home_timeouts[i] == 0 and o.home[i] >= CLOCK_FLOOR:
                next_home = o.home[i]
            if s.away_timeouts[i] == 0 and o.away[i] >= CLOCK_FLOOR:
                next_away = o.away[i]
    return y_home, y_away


def fit_value(built: Built, y_home: np.ndarray, y_away: np.ndarray) -> wp.CrossFit:
    s, g = built.snaps, built.games
    rows = np.flatnonzero(s.readable)
    n = len(rows)
    X = np.vstack(
        [
            team_features(s, g, np.ones(n, dtype=bool), rows=rows),
            team_features(s, g, np.zeros(n, dtype=bool), rows=rows),
        ]
    )
    season = np.concatenate([g.season[s.game[rows]]] * 2)
    return wp.fit(
        X,
        np.concatenate([y_home[rows], y_away[rows]]),
        season,
        TEAM_FEATURES,
        TEAM_MONOTONE,
        regression=True,
    )


def call_values(model: wp.CrossFit, built: Built, calls: list[Call]) -> np.ndarray:
    """What each timeout was worth later, from its caller's side."""
    s, g = built.snaps, built.games
    rows = np.array([c.snap for c in calls])
    X = team_features(
        s,
        g,
        np.array([c.caller_home for c in calls]),
        rows=rows,
        clock=np.array([c.clock for c in calls]),
        timeouts=np.array([c.caller_timeouts - 1 for c in calls]),
        opponent_timeouts=np.array([c.opponent_timeouts for c in calls]),
    )
    return np.maximum(0.0, model.predict(X, g.season[s.game[rows]]))


def clock_values(model, built: Built, calls: list[Call]) -> np.ndarray:
    """
    What the seconds each timeout stopped were worth to its caller: the snap
    at the clock it was called at, against the same snap `OFFENSE_SAVES` or
    `DEFENSE_SAVES` later -- or, where those seconds would have ended the
    half, the half's end. Zero where the clock wasn't running, or more than
    `LATE` seconds were left in the half.
    """
    s, g = built.snaps, built.games
    n = len(calls)
    out = np.zeros(n)
    running = [
        i
        for i, c in enumerate(calls)
        if c.clock_running and half_left(np.array(c.period), np.array(c.clock)) <= LATE
    ]
    if not running:
        return out
    idx = np.array(running)
    sub = [calls[i] for i in running]
    rows = np.array([c.snap for c in sub])
    clock = np.array([c.clock for c in sub])
    period = np.array([c.period for c in sub])
    caller_home = np.array([c.caller_home for c in sub])
    saves = np.where([c.caller_on_offense for c in sub], OFFENSE_SAVES, DEFENSE_SAVES)

    def home(p: np.ndarray, r: np.ndarray) -> np.ndarray:
        return np.where(s.offense_home[r], p, 1 - p)

    stopped = home(_p(model, s, g, rows, clock=clock, period=period), rows)
    later_clock, later_period = clock - saves, period.copy()
    roll = (later_clock <= 0) & np.isin(period, (1, 3))
    later_clock[roll] += PERIOD_SECONDS
    later_period[roll] += 1
    later = np.empty(len(sub))
    alive = later_clock > 0
    if alive.any():
        later[alive] = home(
            _p(
                model,
                s,
                g,
                rows[alive],
                clock=later_clock[alive],
                period=later_period[alive],
            ),
            rows[alive],
        )
    ended = ~alive
    if ended.any():
        r = rows[ended]
        later[ended] = np.where(
            later_period[ended] == 4,
            _final_home(s, r),
            _second_half_kickoff_home(model, s, g, r),
        )
    gain_home = stopped - later
    out[idx] = np.where(caller_home, gain_home, -gain_home)
    return out
