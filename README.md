# Undervisited Radar

Offline ranker for small Roblox games (<25k visits): predicts which
are most likely to reach 100k visits within 30 days. A drift estimate
selects a 50- or 28-feature GBM student blended with logistic
regression. Weights: lzma blob in `model.json` (stdlib only).

Run: `python3 main.py` (`MAKEFUN_INPUT_DIR`/`MAKEFUN_OUTPUT_DIR`,
defaults `/input`, `/output`). License: MIT.
