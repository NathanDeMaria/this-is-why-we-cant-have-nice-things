# this-is-why-we-cant-have-nice-things

How college football coaches spend their timeouts, and what the wasted ones
cost. FBS head coaches, 2014-2026, from ESPN's play-by-play.

```
for s in $(seq 2014 2026); do
  aws s3 sync "s3://<bucket>/processed/plays/league=ncaafb/season=$s" "data/plays/season=$s"
done
uv sync
uv run python -m this_is_why_we_cant_have_nice_things.cli run --first 2014 --last 2026 --out out/full
uv run python -m this_is_why_we_cant_have_nice_things.cli page --out out/full
uv run pytest
```

The plays are endgame's processed layer; the pregame win probabilities are
cassandra's ncaafb replay (`~/.cassandra/replays/ncaafb/glicko_margin_units.parquet`).

`out/full/coaches.md` is the table. One row per head coach with 24+ readable
games: games, timeouts, the count and share of each kind, "not ready"
timeouts per game against what an average coach called with teams as strong
in the same seasons, and the win probability per game given up on the "not
ready" ones.

**The page.** `cli page` writes `docs/index.html`, which GitHub Pages serves:
the kinds explained, and the coach table, sortable and filterable. It's one
file with the numbers inlined (`site.py` fills the `page.html` template), so
re-running `run` then `page` and committing `docs/` is the whole update.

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
- **Games with no timeouts logged.** From 2021 some stats crews stopped
  logging timeouts: 10% of games in 2021, 14% in 2022, 19% in 2023, 22% in
  2024, 12% in 2025, 0.5% in 2026 (0.3-1.3% in 2014-20). It's by venue --
  Buffalo's home games went from 6.1 timeouts a game to 1.0, Akron's 5.5 to
  0.7 -- and the rows are missing from ESPN's own feed, not lost in
  endgame (a 2022 week has the same 608 timeouts raw and processed). Those
  games are left out, and the timeout value model isn't fit on them: both
  teams read as holding three all game.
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
| draw offsides | the offense called it before 4th and less than 5, and then punted (looking past any delay of game or false start): the hard count to get the defense to jump didn't work |
| high leverage | the next play's swing in win probability is in the top 10% of all snaps |
| offense not ready | anything else the offense called |
| defense not ready | anything else the defense called |

"Clock running" is read off the play before: a run, catch or sack that
didn't score, turn it over, draw a flag or (per the text) go out of
bounds. The text marks out of bounds on ~3% of runs and catches, surely
fewer than really went out, so this leans toward "running".

**High leverage** (`leverage.py`) is the swing in the offense's win
probability between the next play working and not, priced by the clock
model below: a first down (or a touchdown, if the line to gain is the goal
line) against no gain -- or, on 4th down, the other team's ball at the
spot; for a field goal, three points against the other team's ball at the
spot or its 20. Punts have none. It uses the play actually run, so a
timeout before a 4th down that ends in a punt isn't high leverage. On
4th and 2 at the opponent's 45 in a tied game in the second quarter, the
model has the offense at 54% if it converts and 38% if it doesn't, a
17-point swing; across 4th-down attempts within one score in the first
three quarters the median swing is about 11. The cut for the top 10% of
snaps is about 8-10 points.

It replaced a "key play" kind -- any 4th down, a two-point try, or 3rd and
goal inside the 5 -- that was 38% timeouts before punts and 17% second
halves with a 17+ point margin, and never saw a big 3rd down. (Two-point
tries can't be seen at all: ESPN folds the try into the touchdown's row.)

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

## The run (2014-2026, 2026-12-08)

102,207 charged timeouts over 2.88M snaps; 250 coaches with 24+ readable
games, 142 with 60+. Of the readable timeouts: offense not ready 40%,
defense not ready 33%, high leverage 13%, clock 10%, icing 2%, draw
offsides 1.6% (about one every 20 team-games; Niumatalolo and Fleck call
one every 7).

- **Value checks out against what happened.** By kind and by quarter, the
  predicted value of one more timeout is within ~0.1 point of what one more
  actually bought. A "not ready" timeout costs about 0.3 points of win
  probability on average; a high-leverage one 0.7; a clock timeout, spent
  later and closer, 1.2. 7.4% of team-halves hit a moment where they needed
  the clock stopped and had nothing left.
- **Coaches differ, and it repeats.** Even seasons against odd, across 229
  coaches with 12+ readable games in each: timeouts per game r = 0.66,
  "not ready" per game 0.64, WP lost per game 0.34 (2014-2023 only: 0.65,
  0.63, 0.37). The habit is stable; its cost is noisier, because it also
  depends on the games. Era trends (fewer "not ready" timeouts per game
  2014 → 2024) feed some of that, since both halves of a coach share an era.
- **Median coach: 0.71 points a game** lost to "not ready" timeouts.
- **Strength.** Strong teams call fewer "not ready" timeouts, but each is
  worth about five times as much as a weak team's (2014-2020: 0.13 points
  at 0-20% pregame, 0.62 at 60-80%), because their games are close late
  and they can use the time. So the raw WP-lost ranking favours good teams
  in competitive games. Comparing a coach with an average coach of teams
  as strong, in the same season, is the fairer read: the `expected_*` and
  `excess_*` columns.

Readable team-games by season: 99% through 2020; 89%, 85%, 79% in
2021-23 (unlogged games); 60% in 2024 and 77% in 2025 (unlogged games and
the home-team glitch); 92% in 2026. With the unlogged games out, timeouts
per team-game are flat: 2.97-3.02 in 2014-20, 2.83-2.92 in 2021-25, 3.01 in
2026, and every kind with them.

## Not done yet

- **WP lost rewards decided games.** A spare timeout is worth nothing in a
  blowout, so coaches of teams that win or lose big lose little per wasted
  timeout. Worth a per-timeout version, or one adjusted for how close the
  games were, beside the per-game one.
- **2021-25 still under-count a little.** With the unlogged games out,
  timeouts per game in 2021-23 are back to 2014-20's ~6. But a team
  trailing by one score at 2:00 of the 4th still finishes with none left
  less often: 62-66% every year 2014-20, then 56%, 49%, 41%, 44%, 52%
  (2021-25) and 56% in 2026. It isn't a few venues (no venue-season
  averages under 3.5 once unlogged games are out). Some may be timeouts
  written to the wrong team -- late in close games the share named for
  the leading team goes from 26-29% to 31-36% in 2020-24, then 24% in
  2026 -- and from 2024 the two-minute timeout gives a trailing team a
  free stop. Unresolved.
- "Not ready" is what's left over; its benefit (a delay of game avoided, a
  busted coverage avoided) isn't netted out.
- The mirrorball template (Makefile, CI, ty) isn't applied yet.
- Overtime is left out.
