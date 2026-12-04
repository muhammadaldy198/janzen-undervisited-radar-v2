# Undervisited Radar: Rank the Next Roblox Breakout

![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/janzen-undervisited-radar-v2/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/janzen-undervisited-radar-v2/reward.svg)

Offline forecaster (`main.py`, Python 3.13, no dependencies). For each
snapshot in `/input/<id>.in` it writes `{"ranked": [...]}` to
`/output/<id>.out`: up to 10 eligible games (under 25,000 visits) likeliest
to pass 100,000 visits within 30 days, likeliest first.

Method: a logistic model fitted on the 12 public practice snapshots and
their published outcomes. Features per game: recent daily level (3- and
7-day), log-growth slopes (whole window, late half, acceleration), growth
ratio, spike shape (max/median), favorite share, average session length,
total visits, age / new-launch flag, up-day share, the daily rate needed to
reach 100,000, a decayed geometric projection of the next 30 days, and the
platform drift measured from established games (with interactions). The
number of picks maximises the expected discounted score under the bounty
scoring rule; a strongly downward-drifting platform — a week where nothing
breaks out — returns an empty list.

Local check on the public examples: 84/100 dev points (example passed
exactly; 10 of 12 practice snapshots at or above the 0.4 bar, including all
three empty weeks).
