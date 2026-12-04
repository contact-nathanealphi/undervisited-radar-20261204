#!/usr/bin/env python3
"""Undervisited Radar v2 -- pick the small games about to break out.

Each input file is one weekly snapshot of games.  For every game still
below 25,000 total visits we estimate how likely it is to cross 100,000
visits in the next 30 days, then answer with the strongest candidates
(at most ten) as ``{"ranked": [...]}``.

The estimate blends two fitted models whose weights live in the text
data file ``model.json`` next to this script: a gradient-boosted tree
ensemble (three seeds, averaged by rank) and a logistic regression.
Both read the same 28 features describing recent growth, level,
stickiness, a decaying 30-day projection and the week's overall drift.
When the platform drift is deeply negative the week is treated as a
no-breakout week and the answer is an empty list.

Python standard library only, fully deterministic, and defensive: any
broken input still yields a valid empty answer instead of a crash.
"""

import bisect
import json
import math
import os
import sys

ELIGIBLE_CEILING = 25000        # only games below this many visits may rank
TARGET_VISITS = 100000          # breakout threshold inside 30 days
MAX_PICKS = 10
DEAD_WEEK_DRIFT = -0.0168       # drift below this -> empty answer

# Cumulative discounted value of the first k ranks: sum 1/log2(i+1).
DISCOUNT_CUM = [1.0, 1.631, 2.131, 2.562, 2.948,
                3.305, 3.638, 3.953, 4.254, 4.544]

_MODEL = None
_MODEL_TRIED = False


# ---------------------------------------------------------------------------
# Model weights (fitted constants shipped as a plain-text data file).

def load_model():
    """Read model.json once; return None when it cannot be used."""
    global _MODEL, _MODEL_TRIED
    if _MODEL_TRIED:
        return _MODEL
    _MODEL_TRIED = True
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "model.json"), "model.json"):
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            weights = data["log_w"]
            mu = data["log_mu"]
            sd = data["log_sd"]
            if len(weights) != len(mu) + 1 or len(mu) != len(sd):
                continue
            _MODEL = {
                "base": float(data["gbm_base"]),
                "lr": float(data["gbm_lr"]),
                "seeds": data["gbm_trees"],
                "log_w": [float(v) for v in weights],
                "log_mu": [float(v) for v in mu],
                "log_sd": [float(v) for v in sd],
            }
            return _MODEL
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Small numeric helpers.

def clamp(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def mean(values):
    return sum(values) / len(values) if values else 0.0


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def pop_sd(values, avg):
    if not values:
        return 0.0
    return math.sqrt(sum((v - avg) ** 2 for v in values) / len(values))


def finite_number(value):
    """Return float(value) for real JSON numbers, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def number_or(value, default=0.0):
    out = finite_number(value)
    return default if out is None else out


def log_slope(series):
    """Least-squares slope of log(visits + 1) against the day index."""
    n = len(series)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in series]
    x_mid = (n - 1) / 2.0
    y_mid = mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - x_mid
        num += dx * (y - y_mid)
        den += dx * dx
    return num / den if den else 0.0


def project_30(level, growth, decay):
    """Sum of the next 30 days if daily growth decays geometrically."""
    current = level
    total = 0.0
    g = growth
    for _ in range(30):
        current *= math.exp(g)
        total += current
        g *= decay
    return total


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def tree_value(node, x):
    """Walk one fitted tree: leaf is [value], node is [feat, thr, l, r]."""
    while len(node) > 1:
        node = node[2] if x[int(node[0])] <= node[1] else node[3]
    return float(node[0])


# ---------------------------------------------------------------------------
# Turning one game record into raw signals.

def read_game(game):
    """Extract the per-game signals, or None for an unusable record."""
    gid = game.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    visits = finite_number(game.get("visits"))
    if visits is None:
        return None

    raw_series = game.get("daily_visits")
    series = []
    if isinstance(raw_series, list):
        for item in raw_series:
            series.append(max(0.0, number_or(item, 0.0)))

    # Age: a missing / non-numeric / zero age falls back to the length of
    # the recorded history, for trimming and for the age features alike.
    age_value = finite_number(game.get("days_since_release"))
    if age_value is None or int(age_value) <= 0:
        days = len(series)
    else:
        days = int(age_value)

    # A game younger than its recorded window only lived its last `days`
    # days; leftover leading zeros are pre-release padding.
    if 1 <= days < len(series):
        series = series[-days:]
    while len(series) > 1 and series[0] == 0.0:
        series.pop(0)

    slope = log_slope(series)
    slope7 = log_slope(series[-7:])
    slope3 = log_slope(series[-3:])
    level = 0.65 * mean(series[-3:]) + 0.35 * mean(series[-7:])

    med = median(series)
    peak = max(series) if series else 0.0
    last = series[-1] if series else 0.0
    peak_at = series.index(peak) if series else 0
    peakpos = (len(series) - 1 - peak_at) if series else 0
    spike = 1.0 if (med > 0 and peak > 2.2 * med
                    and last < 0.55 * peak) else 0.0

    if len(series) >= 2:
        ups = sum(1 for i in range(1, len(series))
                  if series[i] > series[i - 1]) / (len(series) - 1)
    else:
        ups = 0.0

    # Volatility of day-to-day log changes.  A perfectly flat stretch of
    # more than one change is coded as 1.0, matching the fitted model.
    diffs = [math.log(series[i] + 1.0) - math.log(series[i - 1] + 1.0)
             for i in range(1, len(series))]
    if len(diffs) > 1:
        vol = pop_sd(diffs, mean(diffs))
        if vol == 0.0:
            vol = 1.0
    else:
        vol = 0.0

    if len(series) >= 7:
        rec_ratio = mean(series[-3:]) / (mean(series[-7:-3]) + 1.0)
    else:
        rec_ratio = 1.0

    favorites = number_or(game.get("favorites"), 0.0)
    return {
        "id": gid,
        "visits": visits,
        "days": days,
        "slope": slope,
        "slope7": slope7,
        "slope3": slope3,
        "level": level,
        "spike": spike,
        "ups": ups,
        "vol": vol,
        "rec_ratio": rec_ratio,
        "last": last,
        "peak": peak,
        "peakpos": peakpos,
        "fav_ratio": favorites / visits if visits > 0 else 0.0,
        "session": number_or(game.get("avg_session_min"), 0.0),
    }


# ---------------------------------------------------------------------------
# Feature vector, model scores and rank blending.

def feature_vector(rec, drift, favz, sessz, pct):
    """The 28 fitted features, in the exact order used when fitting."""
    slope_c = clamp(rec["slope"], -0.10, 0.30)
    slope7_c = clamp(rec["slope7"], -0.10, 0.30)
    slope3_c = clamp(rec["slope3"], -0.15, 0.40)
    sticky = 0.5 * (favz + sessz)
    level = rec["level"]
    days = rec["days"]

    need = max(TARGET_VISITS - rec["visits"], 1.0)
    need_rate = level / (need / 30.0)

    decay = clamp(0.90 + 0.045 * sticky, 0.80, 0.985)
    margin = math.log(
        (project_30(level, slope_c + 0.5 * drift, decay) + 1.0) / need)
    margin7 = math.log(
        (project_30(level, slope7_c + 0.5 * drift, decay) + 1.0) / need)
    margin_flat = math.log((level * 30.0 + 1.0) / need)

    raw = [
        math.log(need_rate + 0.01),                    # 0
        slope_c,                                       # 1
        slope_c - drift,                               # 2
        slope7_c,                                      # 3
        sticky,                                        # 4
        rec["spike"],                                  # 5
        rec["ups"],                                    # 6
        margin,                                        # 7
        math.log(level + 1.0),                         # 8
        min(60, days) / 60.0,                          # 9
        drift,                                         # 10
        slope7_c - slope_c,                            # 11
        slope3_c,                                      # 12
        math.log(rec["rec_ratio"] + 0.05),             # 13
        rec["vol"],                                    # 14
        favz,                                          # 15
        sessz,                                         # 16
        margin7,                                       # 17
        margin_flat,                                   # 18
        pct[0],                                        # 19 pct slope
        pct[1],                                        # 20 pct level
        pct[2],                                        # 21 pct slope7
        rec["last"] / rec["peak"] if rec["peak"] else 0.0,  # 22
        rec["peakpos"] / 14.0,                         # 23
        1.0 if days < 14 else 0.0,                     # 24
        math.log(min(days, 365) + 1.0),                # 25
        slope_c * sticky,                              # 26
        margin * sticky,                               # 27
    ]
    # Absurd magnitudes (e.g. a projection overflowing to infinity) must
    # not leak NaN/inf into the model scores; fold them to a large finite
    # value with the same sign.  Ordinary snapshots are untouched.
    return [v if math.isfinite(v)
            else (1e6 if v > 0 else -1e6 if v < 0 else 0.0) for v in raw]


def rank_scores(scored):
    """Map id -> 1 - rank/n for (id, score) pairs, best score first."""
    ordered = sorted(scored, key=lambda pair: (-pair[1], pair[0]))
    n = len(ordered)
    return {gid: 1.0 - rank / n for rank, (gid, _) in enumerate(ordered)}


def choose_length(ordered_combined, drift):
    """List length with the best expected discounted gain."""
    if drift > 0.02:
        expected = 12
    elif drift > 0.002:
        expected = 7
    elif drift > -0.005:
        expected = 5
    else:
        expected = 3
    cap = min(expected, MAX_PICKS)

    best_len = 0
    best_value = -1.0
    gain = 0.0
    limit = min(MAX_PICKS, len(ordered_combined))
    for length in range(1, limit + 1):
        gain += ordered_combined[length - 1][1] / math.log2(length + 1)
        value = gain / DISCOUNT_CUM[max(length, cap) - 1]
        if value > best_value:
            best_value = value
            best_len = length
    return best_len


def rank_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    model = load_model()
    if model is None:
        return []

    records = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        rec = read_game(game)
        if rec is None or rec["id"] in seen:
            continue
        seen.add(rec["id"])
        records.append(rec)
    if not records:
        return []

    # Platform drift: median slope of the established games, falling back
    # to every game when the snapshot has none.  A deeply negative drift
    # marks a week where nothing is expected to break out.
    established = [r["slope"] for r in records
                   if r["visits"] >= ELIGIBLE_CEILING]
    drift = median(established) if established else median(
        [r["slope"] for r in records])
    if drift < DEAD_WEEK_DRIFT:
        return []

    eligible = [r for r in records if r["visits"] < ELIGIBLE_CEILING]
    if not eligible:
        return []

    # Stickiness z-scores are taken across the whole snapshot; a zero
    # spread divides by 1.0 instead, as in the fitted model.
    favs = [r["fav_ratio"] for r in records]
    sessions = [r["session"] for r in records]
    fav_mu, ses_mu = mean(favs), mean(sessions)
    fav_sd = pop_sd(favs, fav_mu) or 1.0
    ses_sd = pop_sd(sessions, ses_mu) or 1.0

    # Percentiles of slope / level / slope7 inside the eligible pool.
    sorted_slope = sorted(r["slope"] for r in eligible)
    sorted_level = sorted(r["level"] for r in eligible)
    sorted_slope7 = sorted(r["slope7"] for r in eligible)
    n_elig = len(eligible)

    def percentile(sorted_values, value):
        return bisect.bisect_right(sorted_values, value) / n_elig

    features = {}
    for rec in eligible:
        pct = (percentile(sorted_slope, rec["slope"]),
               percentile(sorted_level, rec["level"]),
               percentile(sorted_slope7, rec["slope7"]))
        features[rec["id"]] = feature_vector(
            rec, drift,
            (rec["fav_ratio"] - fav_mu) / fav_sd,
            (rec["session"] - ses_mu) / ses_sd,
            pct)

    # Bagged GBM rank score: average the per-seed rank scores.
    bag = {rec["id"]: 0.0 for rec in eligible}
    for seed_trees in model["seeds"]:
        seed_scored = []
        for rec in eligible:
            x = features[rec["id"]]
            total = model["base"] + model["lr"] * sum(
                tree_value(tree, x) for tree in seed_trees)
            seed_scored.append((rec["id"], total))
        for gid, rs in rank_scores(seed_scored).items():
            bag[gid] += rs / len(model["seeds"])

    # Logistic rank score on standardised features.
    weights, mu, sd = model["log_w"], model["log_mu"], model["log_sd"]
    log_scored = []
    for rec in eligible:
        x = features[rec["id"]]
        z = weights[0]
        for j in range(len(x)):
            spread = sd[j] if sd[j] else 1.0
            z += weights[j + 1] * (x[j] - mu[j]) / spread
        log_scored.append((rec["id"], sigmoid(z)))
    log_rank = rank_scores(log_scored)

    combined = sorted(
        ((rec["id"], 0.75 * bag[rec["id"]] + 0.25 * log_rank[rec["id"]])
         for rec in eligible),
        key=lambda pair: (-pair[1], pair[0]))

    length = choose_length(combined, drift)
    return [gid for gid, _ in combined[:length]]


# ---------------------------------------------------------------------------
# File driver: every *.in gets a matching *.out, always valid JSON.

def answer_for(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        return rank_snapshot(snapshot)
    except Exception:
        return []


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = answer_for(os.path.join(in_dir, name))
        try:
            with open(os.path.join(out_dir, name[:-3] + ".out"),
                      "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"ranked": ranked}) + "\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
