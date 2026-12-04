# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout".

`main.py` (Python 3.13, standard library only) reads one snapshot JSON from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
(visits < 25,000) to `/output/<id>.out`: the games most likely to pass
100,000 visits within the next 30 days, likeliest first.

Method in brief: each game gets a breakout probability from a small logistic
model over features of its 14-day visit series — current level versus the
daily rate it needs, log-linear growth slope (overall, recent, and relative
to the platform drift read from established games in the same snapshot), a
30-day projection margin with stickiness-based growth decay (favorites per
visit and session length), spike and consistency terms. The list length is
chosen to maximize the expected discounted score for the week type implied
by the platform drift; a strongly shrinking week yields an empty list.

Deterministic, no network, runs in well under the per-case time cap.
