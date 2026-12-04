# Undervisited Radar

A small forecaster for the make.fun "Undervisited Radar" bounty: given one
snapshot of game records, it ranks the games still under 25,000 total visits
by how likely they are to pass 100,000 visits within the next 30 days.

## How it works (v2)

For each game the program cleans the daily-visit history (pre-release zero
days dropped, the window trimmed to the game's age) and derives 28 signals:
log-growth slopes over the full window, 7 days and 3 days; a
recency-weighted level; a one-day-spike flag; the share of up days; the
volatility of daily log changes; recent-versus-earlier momentum; peak
recency; favourite share and session length z-scored across the snapshot
(their average is the stickiness score); percentiles of slope, level and
7-day slope inside the eligible pool; and three 30-day projection margins
that compare a geometrically decaying growth projection (slower decay for
stickier games) against the visits still needed to reach 100,000. The
platform drift — the median slope of established games — sets the week's
regime: a drift below −0.0168 means an empty answer.

Two fitted models read those features, with their weights shipped as the
plain-text data file `model.json`: a gradient-boosted tree ensemble
(three seeds of 60 trees, bagged by rank) and a logistic regression.
Their rank scores are blended 0.75 / 0.25, games are ordered by the blend,
and the list length (1–10) is chosen to maximise the expected discounted
gain under the scoring rule, using a drift-dependent estimate of how many
breakouts the week holds.

On the 12 public practice snapshots v2 scores between 0.47 and 1.00 per
case (mean 0.73), passing every case's bar, including the three
no-breakout weeks answered with an empty list.

## Usage

`main.py` (Python 3.13, standard library only) reads every `*.in` file in
the input directory (`$MAKEFUN_INPUT_DIR`, default `/input`) and writes a
matching `*.out` JSON file `{"ranked": [...]}` to the output directory
(`$MAKEFUN_OUTPUT_DIR`, default `/output`). It loads its fitted weights
from `model.json` in the same directory. Output is deterministic, runs in
well under a second per snapshot, and stays valid (an empty list) even
for malformed input.

## License

MIT — see `LICENSE`.
