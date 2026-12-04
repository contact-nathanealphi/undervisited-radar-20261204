#!/usr/bin/env python3
"""Undervisited Radar: rank small games likeliest to break out in 30 days.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25000) to /output/<id>.out.

Each eligible game gets a breakout probability from a small logistic model
over features of its 14-day visit series: current level against the daily
rate it needs, log-linear growth slopes (whole window, recent week, and
relative to the platform drift read from the established games in the same
snapshot), a 30-day projection margin whose growth decays with how sticky
the game looks (favorites per visit and average session length, compared
with the rest of the snapshot), plus spike and consistency terms. The list
length is chosen to maximize the expected discounted score for the week
type the platform drift implies; a strongly shrinking week, where nothing
is expected to break out, yields an empty list.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON = 30

# Logistic model constants, fitted on the public practice snapshots.
# Features are standardized with MU/SD before WEIGHTS are applied.
BIAS = -4.789
MU = [-2.842, 0.0198, 0.0209, 0.0216, 0.0513, 0.1135, 0.4557, -3.1178,
      4.7667, 0.5781, -0.0011]
SD = [1.1277, 0.0856, 0.0821, 0.1048, 0.9081, 0.3173, 0.1939, 1.9515,
      1.5563, 0.3772, 0.0185]
WEIGHTS = [0.388, 0.325, 0.193, -0.069, 0.392, -0.577, 0.065, 0.391,
           0.374, -0.113, 0.647]

# Discount denominators D[k] for a list scored against k counted picks.
DISCOUNT = [1.0, 1.631, 2.131, 2.562, 2.948, 3.305, 3.638, 3.953, 4.254, 4.544]
ZERO_DRIFT = -0.017  # platform drift below this: expect no breakouts


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _slope_log(series):
    """Least-squares slope of log(d+1) over the given daily counts."""
    n = len(series)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(d + 1.0) for d in series]
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return num / den


def _live_days(daily, days_since_release):
    """Daily counts since release (leading pre-release zeros removed)."""
    d = [max(0, int(x)) for x in daily] if daily else []
    if days_since_release and days_since_release < len(d):
        d = d[-days_since_release:]
    while len(d) > 1 and d[0] == 0:
        d = d[1:]
    return d or [0]


def _project30(level, slope, decay):
    """Sum of the next 30 days if daily growth decays geometrically."""
    total = 0.0
    cur = max(level, 0.0)
    g = slope
    for _ in range(HORIZON):
        cur *= math.exp(g)
        total += cur
        g *= decay
    return total


def _features(game):
    daily = _live_days(game.get("daily_visits") or [],
                       game.get("days_since_release"))
    visits = int(game.get("visits") or 0)
    favorites = int(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0.0)
    slope = _slope_log(daily)
    slope7 = _slope_log(daily[-7:])
    level = 0.65 * _mean(daily[-3:]) + 0.35 * _mean(daily[-7:])
    peak = max(daily)
    med = _median(daily)
    last = daily[-1]
    spike = 1.0 if (med > 0 and peak > 2.2 * med and last < 0.55 * peak) else 0.0
    ups = (sum(1 for a, b in zip(daily, daily[1:]) if b > a)
           / max(len(daily) - 1, 1))
    return {
        "id": str(game.get("id")),
        "visits": visits,
        "slope": slope,
        "slope7": slope7,
        "level": level,
        "spike": spike,
        "ups": ups,
        "fav_ratio": favorites / visits if visits > 0 else 0.0,
        "session": session,
        "age": min(60, int(game.get("days_since_release") or 60)) / 60.0,
    }


def _probability(feat, drift, sticky):
    slope = min(0.30, max(-0.10, feat["slope"]))
    slope7 = min(0.30, max(-0.10, feat["slope7"]))
    need = max(TARGET - feat["visits"], 1)
    need_rate = feat["level"] / (need / 30.0)
    decay = min(0.985, max(0.80, 0.90 + 0.045 * sticky))
    margin = math.log((_project30(feat["level"], slope + 0.5 * drift, decay)
                       + 1.0) / need)
    x = [math.log(need_rate + 0.01), slope, slope - drift, slope7, sticky,
         feat["spike"], feat["ups"], margin, math.log(feat["level"] + 1.0),
         feat["age"], drift]
    z = BIAS + sum(w * (v - m) / s for w, v, m, s in zip(WEIGHTS, x, MU, SD))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def rank_games(snapshot):
    games = snapshot.get("games") or []
    feats = [_features(g) for g in games if isinstance(g, dict)]
    if not feats:
        return []

    # Platform drift: median growth slope of the established games.
    established = [f["slope"] for f in feats if f["visits"] >= ELIGIBLE_MAX]
    drift = _median(established) if established else _median(
        [f["slope"] for f in feats])

    favs = [f["fav_ratio"] for f in feats]
    sess = [f["session"] for f in feats]
    fav_mu, sess_mu = _mean(favs), _mean(sess)
    fav_sd = math.sqrt(_mean([(v - fav_mu) ** 2 for v in favs])) or 1.0
    sess_sd = math.sqrt(_mean([(v - sess_mu) ** 2 for v in sess])) or 1.0

    scored = []
    for f in feats:
        if f["visits"] >= ELIGIBLE_MAX:
            continue
        sticky = 0.5 * ((f["fav_ratio"] - fav_mu) / fav_sd
                        + (f["session"] - sess_mu) / sess_sd)
        scored.append((f["id"], _probability(f, drift, sticky)))
    if not scored:
        return []

    # A strongly shrinking platform week: expect no breakouts at all.
    if drift < ZERO_DRIFT:
        return []

    scored.sort(key=lambda t: (-t[1], t[0]))

    # Expected number of breakouts for this week type, from the drift.
    if drift > 0.02:
        expected = 14
    elif drift > 0.002:
        expected = 6
    elif drift > -0.005:
        expected = 5
    else:
        expected = 3

    # Pick the list length with the best expected discounted score.
    best_len, best_value, gain = 0, 0.0, 0.0
    for i in range(min(10, len(scored))):
        gain += scored[i][1] / math.log2(i + 2)
        value = gain / DISCOUNT[max(i + 1, min(expected, 10)) - 1]
        if value > best_value:
            best_value, best_len = value, i + 1
    return [gid for gid, _ in scored[:best_len]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_games(snapshot)
        except Exception:
            ranked = []
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
