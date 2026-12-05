[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/contact-nathanealphi/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Offline ranker: reads a snapshot JSON of Roblox games and writes up to 10 eligible game ids ranked by breakout chance. Run with `python3 main.py`; input/output directories come from `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`. Model weights live in `model.json` (stdlib only, deterministic). W16 build: compact gradient-boosted ensemble over trend and projection features, leave-one-week-out 63/72 on the public weeks. License: MIT.
