# this-is-why-we-cant-have-nice-things

How college football coaches spend their timeouts, and what the wasted ones
cost. FBS head coaches, 2014-2026, from ESPN's play-by-play.

```
for s in $(seq 2014 2026); do
  aws s3 sync "s3://<bucket>/processed/plays/league=ncaafb/season=$s" "data/plays/season=$s"
done
uv sync
uv run python -m this_is_why_we_cant_have_nice_things.cli run --first 2014 --last 2026 --out out/full
uv run python -m this_is_why_we_cant_have_nice_things.cli reliability --out out/full
uv run pytest
```

The plays are endgame's processed layer; the pregame win probabilities are
cassandra's ncaafb replay (`~/.cassandra/replays/ncaafb/glicko_margin_units.parquet`).

`out/full/coaches.md` is the table. One row per head coach with 24+ readable
games: games, timeouts, the count and share of each kind, and the win
probability per game given up on the "not ready" ones.

## 1. Which rows are a team's timeout (`ledger.py`)

ESPN writes a stoppage as a `Timeout` row, `Timeout Western Michigan, clock
09:11`, and nothing says how many a team has left. So they're counted --
three per half -- and a team-half that comes out over three is the test of
the rules.

- **Who called it.** Through 2024 the row's team id is the team with the
  ball (99.5% of rows match the next snap's offense), so the caller is the
  team the *text* names. The text's spellings vary by era ("NO DAKOTA ST");
  each spelling is matched to the one team id present in every game it
  appears in. From 2026 the row id is the caller. 2025 switched partway,
  so it's decided per game.
- **TV timeouts.** From 2021 the feed writes TV timeouts as team timeouts at
  dead balls: after a score, a kick, a turnover, a change of possession.
  Those are dropped from 2021 on. (Before 2021 those rows are real -- keeping
  them adds 0.2 a game and barely moves the over-three rate.)
- **The two-minute timeout** (2024 on) is written as a team's at exactly
  2:00 of the 2nd and 4th quarters, and dropped.
- **2024-25 home-team glitch.** In about a quarter of 2024 games every
  timeout is written to the home team; one team really calling all of a
  game's 4+ happens in about 3%. Those games can't be read and are left
  out.
- **Over three.** Anything still over three in a team-half is left out of
  the table, with that team-game.

| seasons | rows in a team-half over three |
|---|---|
| 2014-2020 | 0.1-0.8% |
| 2021-2023 | 3-5% |
| 2024-2026 | 9-11% |

`out/full/seasons.csv` has, per season, the share of team-games readable and
each kind per team-game.

From 2021, and much more from 2024, some TV timeouts arrive that aren't at a
dead ball, and nothing in the row separates them from a team's: same
clock, same play before, same real-time gap. Where they push a half over
three the half is dropped; where they don't, they're in the table as
timeouts. So **2024-26 counts are inflated**, mostly in the "not ready"
kinds; compare coaches within an era.

## 2. What kind it was (`classify.py`)

Intent isn't visible; the situation is. In order:

| kind | test |
|---|---|
| clock | the clock was running, it's the last 5 minutes of a half, and the seconds stopped were worth 0.5+ points of win probability to the caller |
| icing | the defense called it and the next play is a field goal |
| key play | the next snap is a 4th down, a two-point try, or 3rd and goal inside the 5 |
| offense not ready | anything else the offense called |
| defense not ready | anything else the defense called |

"Clock running" is read off the play before: a run, catch or sack that
didn't score, turn it over, draw a flag or (per the text) go out of
bounds. The text marks out of bounds on ~3% of runs and catches, surely
fewer than really went out, so this leans toward "running".

## 3. What a timeout is worth later (`value.py`, `wp.py`)

Judged when it was called, not by how the game went.

**The first try, and why it's not used.** A win probability model with each
side's timeouts in it, valuing a timeout as WP with *k* left minus *k - 1*.
It came out backwards -- a first-quarter timeout worth more than a
fourth-quarter one -- and scored worse out of sample than the same model
without timeouts. Teams that still hold their timeouts are different teams
in different games, and no feature fixes that.

**What's used instead: a timeout is worth the clock it would later save.**

1. *What a stopped clock is worth.* Late in a half (last 5 minutes), before
   each snap that followed a running-clock play, a timeout would have
   brought the snap sooner: by 14 seconds for an offense (a trailing
   offense snaps 18 s after a play ends, 4 s after its own timeout) or 26
   for a defense (a leading offense takes 28 s, 2 s after the defense's
   timeout) -- measured on 2026, where the feed has both clocks. Those
   seconds are priced by a win probability model *with no timeouts in it*.
   If the clock ran out on a half's last play, the timeout would have
   bought one more snap from where that play left the ball.
2. *The first time a team needed one and had none.* For each team at each
   snap: the value at the first later moment in the half when it had no
   timeouts and the stopped clock was worth 0.5+ points. Zero if that never
   happened. That's what one more timeout would actually have bought.
3. *Expected, not realised.* Regressed (gradient boosting, cross-fit by
   season) on the situation -- score, clock, field, pregame strength, both
   sides' timeouts -- it's what one more timeout is worth in a situation
   like this. A timeout called with *k* left costs that prediction at
   *k - 1*.

**The clock model.** Gradient boosting on score, clock, field, possession,
cassandra's pregame win probability, who gets the second-half kickoff and
rule-era flags. Its steps in time differenced into noise at first -- a
leading team "gained" from a stopped clock as often as a trailing one --
because the feed's snap clock is coarse (40-70% of consecutive plays share
a reading before 2024). So it's four models, each monotone in time the way
football is: first half (more time never hurts the team with the ball, which
can always kneel), second half trailing (more time never hurts), leading
(never helps), tied (never hurts the team with the ball). That brought a
leading team's false "gain" from 20-30% of snaps to 0-7%.

## 4. The table (`report.py`)

- **WP lost / game** = the summed value of the coach's "not ready" timeouts,
  over their readable games, in points of win probability (1.00 = one
  percentage point), ± its standard error across games.
- A team-game counts only if the ledger can be read for that team; its
  timeouts and its games leave together.
- Coaches are say-youll-remember-me's: the infobox head coach, with interim
  coaches from the date they took over. FBS only.

## Not done yet

- No year-to-year reliability check: whether a coach's "not ready" rate
  repeats season to season, which is what would make the ranking more than
  noise.
- "Not ready" is what's left over; its benefit (a delay of game avoided, a
  busted coverage avoided) isn't netted out.
- Overtime is left out.
