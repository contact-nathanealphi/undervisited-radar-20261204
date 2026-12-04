# Undervisited Radar

A small forecaster for the make.fun "Undervisited Radar" bounty: given one
snapshot of game records, it ranks the games still under 25,000 total visits
by how likely they are to pass 100,000 visits within the next 30 days.

## How it works

For each game the program cleans the 14-day visit history (pre-release zero
days dropped) and derives a log-growth slope, a recent 7-day slope, a
recency-weighted level, a one-day-spike flag, the share of up days, and a
stickiness score from favourite share and session length (z-scored within
the snapshot). The platform drift — the median slope of established games —
sets the week's regime: strongly negative drift means an empty answer.

A fitted logistic model combines these signals with a 30-day projection
(growth decays geometrically, slower for stickier games) into a breakout
probability per eligible game. Picks are ordered by probability, and the
list length (0–10) is chosen to maximise the expected discounted gain
under the scoring rule, using a drift-dependent estimate of how many
breakouts the week holds.

## Usage

`main.py` (Python 3.13, standard library only) reads every `*.in` file in
the input directory (`$MAKEFUN_INPUT_DIR`, default `/input`) and writes a
matching `*.out` JSON file `{"ranked": [...]}` to the output directory
(`$MAKEFUN_OUTPUT_DIR`, default `/output`). Output is deterministic and
stays valid (an empty list) even for malformed input.

## License

MIT — see `LICENSE`.
