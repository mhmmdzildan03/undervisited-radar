# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mhmmdzildan03/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mhmmdzildan03/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>

An offline program that reads one JSON snapshot of game records and
ranks the games under 25,000 total visits most likely to pass 100,000
visits within the next 30 days.

## Approach

- **Per-game ranker.** A logistic regression over 18 features per
  eligible game: visit level, favorites share, session length, age,
  7-day and 3-day growth, log-trend slope, acceleration, spike ratio,
  day-to-day volatility, zero-visit days, last-3-day share, last-day
  visits, flat and growth-compounded 30-day projections, the growth
  rate still needed to reach 100k, and the recent daily rate.
- **Platform-drift calibration.** The median growth of *every* game in
  the snapshot (eligible or not) reveals what kind of week it is. A
  linear fit on that drift estimates the week's breakout count; the
  per-game probabilities are rescaled to sum to that estimate, and a
  strongly negative drift marks a dead week, answered with an empty
  list.
- **Expected-score list length.** The output length (0–10 picks) is
  chosen by maximising the expected contest score under a Poisson
  model of the breakout count, trading off the value of extra picks
  against the denominator they add when wrong.

The program is a single dependency-free Python file (`main.py`). For
each case it reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`; it also accepts an
input/output file pair as arguments, or a snapshot on stdin with the
answer on stdout. It is fully deterministic and runs each case in
well under the 2-second limit.
