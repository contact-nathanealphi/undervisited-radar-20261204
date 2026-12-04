#!/usr/bin/env python3
"""Undervisited Radar: rank small games by breakout likelihood.

Reads every ``*.in`` snapshot in the input directory and writes a matching
``*.out`` file holding ``{"ranked": [...]}`` with at most ten eligible game
ids (total visits below 25,000), likeliest to reach 100,000 visits within
30 days first.  A logistic model over growth, level, stickiness and a
30-day projection produces a probability per game; the list length is
chosen to maximise the expected discounted gain under the scoring rule,
and a strongly negative platform drift yields an empty list (a week in
which nothing is expected to break out).

Standard library only.  Deterministic: no randomness, stable ordering.
Any malformed input still produces a valid empty answer.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted constants (standardisation moments and logistic weights).
# Feature order:
#   0 log(need_rate + 0.01)   1 slope (clamped)      2 slope - drift
#   3 slope7 (clamped)        4 sticky               5 spike flag
#   6 ups                     7 projection margin    8 log(level + 1)
#   9 age                    10 platform drift
MU = [-2.842, 0.0198, 0.0209, 0.0216, 0.0513, 0.1135,
      0.4557, -3.1178, 4.7667, 0.5781, -0.0011]
SD = [1.1277, 0.0856, 0.0821, 0.1048, 0.9081, 0.3173,
      0.1939, 1.9515, 1.5563, 0.3772, 0.0185]
WEIGHTS = [0.388, 0.325, 0.193, -0.069, 0.392, -0.577,
           0.065, 0.391, 0.374, -0.113, 0.647]
INTERCEPT = -4.789

# Cumulative rank discounts D[k] = sum_{i=1}^{k+1} 1 / log2(i + 1).
DISCOUNT_CUM = [1.0, 1.631, 2.131, 2.562, 2.948,
                3.305, 3.638, 3.953, 4.254, 4.544]

ELIGIBLE_LIMIT = 25000     # visits strictly below this may be picked
BREAKOUT_TARGET = 100000   # visits to reach within 30 days
MAX_PICKS = 10
ZERO_WEEK_DRIFT = -0.017   # below this drift, answer with an empty list


# --------------------------------------------------------------------------
# Small numeric helpers.

def clamp(value, lo, hi):
    return lo if value < lo else hi if value > hi else value


def mean(values):
    return sum(values) / len(values) if values else 0.0


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def population_sd(values, avg):
    if not values:
        return 0.0
    return math.sqrt(sum((v - avg) ** 2 for v in values) / len(values))


def ols_slope(series):
    """Least-squares slope of log(d + 1) against day index 0..n-1."""
    n = len(series)
    if n < 2:
        return 0.0
    ys = [math.log(d + 1.0) for d in series]
    x_bar = (n - 1) / 2.0
    y_bar = mean(ys)
    num = sum((i - x_bar) * (ys[i] - y_bar) for i in range(n))
    den = sum((i - x_bar) ** 2 for i in range(n))
    return num / den if den else 0.0


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def as_number(value, default=0.0):
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


# --------------------------------------------------------------------------
# Per-game feature extraction.

def clean_series(game):
    """Daily visits with pre-release zero days removed.

    When the game is younger than the recorded window, only its last
    ``days_since_release`` days are real; any remaining leading zeros
    (e.g. a missing or inconsistent age) are dropped as pre-release days.
    """
    raw = game.get("daily_visits")
    series = []
    if isinstance(raw, list):
        for item in raw:
            series.append(max(0.0, as_number(item, 0.0)))
    days = game.get("days_since_release")
    if isinstance(days, bool) or not isinstance(days, (int, float)):
        days = len(series)
    days = int(days)
    if 1 <= days < len(series):
        series = series[-days:]
    while len(series) > 1 and series[0] == 0.0:
        series.pop(0)
    return series, days


def game_features(game):
    series, days = clean_series(game)
    visits = as_number(game.get("visits"), 0.0)
    favorites = as_number(game.get("favorites"), 0.0)
    session = as_number(game.get("avg_session_min"), 0.0)

    slope = ols_slope(series)
    slope7 = ols_slope(series[-7:])
    level = 0.65 * mean(series[-3:]) + 0.35 * mean(series[-7:])

    med = median(series)
    peak = max(series) if series else 0.0
    last = series[-1] if series else 0.0
    spike = 1.0 if (med > 0 and peak > 2.2 * med and last < 0.55 * peak) else 0.0

    if len(series) >= 2:
        ups = sum(1 for i in range(1, len(series))
                  if series[i] > series[i - 1]) / (len(series) - 1)
    else:
        ups = 0.0

    return {
        "id": game.get("id"),
        "visits": visits,
        "slope": slope,
        "slope7": slope7,
        "level": level,
        "spike": spike,
        "ups": ups,
        "fav_ratio": (favorites / visits) if visits > 0 else 0.0,
        "session": session,
        "age": min(60, max(days, 0)) / 60.0,
    }


def breakout_probability(feat, drift, sticky):
    slope_c = clamp(feat["slope"], -0.10, 0.30)
    slope7_c = clamp(feat["slope7"], -0.10, 0.30)
    level = feat["level"]

    need = max(BREAKOUT_TARGET - feat["visits"], 1.0)
    need_rate = level / (need / 30.0)

    # 30-day projection: daily growth starts at slope + half the platform
    # drift and decays geometrically; stickier games decay more slowly.
    decay = clamp(0.90 + 0.045 * sticky, 0.80, 0.985)
    growth = slope_c + 0.5 * drift
    current = level
    projected = 0.0
    for _ in range(30):
        current *= math.exp(growth)
        projected += current
        growth *= decay
    margin = math.log((projected + 1.0) / need)

    x = [
        math.log(need_rate + 0.01),
        slope_c,
        slope_c - drift,
        slope7_c,
        sticky,
        feat["spike"],
        feat["ups"],
        margin,
        math.log(level + 1.0),
        feat["age"],
        drift,
    ]
    z = INTERCEPT
    for i in range(len(x)):
        z += WEIGHTS[i] * (x[i] - MU[i]) / SD[i]
    return sigmoid(z)


# --------------------------------------------------------------------------
# Snapshot ranking.

def rank_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []

    feats = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid or gid in seen:
            continue
        if isinstance(game.get("visits"), bool) or \
                not isinstance(game.get("visits"), (int, float)):
            continue
        seen.add(gid)
        feats.append(game_features(game))
    if not feats:
        return []

    # Platform drift: median growth of established games, else of all.
    established = [f["slope"] for f in feats if f["visits"] >= ELIGIBLE_LIMIT]
    drift = median(established) if established else median(
        [f["slope"] for f in feats])

    if drift < ZERO_WEEK_DRIFT:
        return []

    # Stickiness: snapshot-wide z-scores of favourite share and session.
    favs = [f["fav_ratio"] for f in feats]
    sessions = [f["session"] for f in feats]
    fav_mu, ses_mu = mean(favs), mean(sessions)
    fav_sd, ses_sd = population_sd(favs, fav_mu), population_sd(sessions, ses_mu)

    def z_of(value, mu, sd):
        return (value - mu) / sd if sd > 0 else 0.0

    scored = []
    for f in feats:
        if f["visits"] >= ELIGIBLE_LIMIT:
            continue
        sticky = 0.5 * (z_of(f["fav_ratio"], fav_mu, fav_sd)
                        + z_of(f["session"], ses_mu, ses_sd))
        scored.append((f["id"], breakout_probability(f, drift, sticky)))
    if not scored:
        return []

    # Highest probability first; ties broken by ascending id.
    scored.sort(key=lambda item: (-item[1], item[0]))

    if drift > 0.02:
        expected = 14
    elif drift > 0.002:
        expected = 6
    elif drift > -0.005:
        expected = 5
    else:
        expected = 3
    denom_rank = min(expected, MAX_PICKS)

    # Pick the list length maximising expected score: cumulative discounted
    # gain over the discount sum for max(L, expected) ranks.
    best_len = 0
    best_value = 0.0
    gain = 0.0
    for length in range(1, min(MAX_PICKS, len(scored)) + 1):
        gain += scored[length - 1][1] / math.log2(length + 1)
        value = gain / DISCOUNT_CUM[max(length, denom_rank) - 1]
        if value > best_value:
            best_value = value
            best_len = length
    return [gid for gid, _ in scored[:best_len]]


# --------------------------------------------------------------------------
# File driver: one answer per input file, always valid JSON.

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
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"ranked": ranked}))
                handle.write("\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
