"""Undervisited Radar v3: regime-blend breakout ranker.

Reads snapshot JSON files (*.in) describing Roblox games and ranks the
undervisited games most likely to break out (reach 100k visits) within
30 days. A market-wide drift estimate selects the model: in calm or
rising markets a 50-feature gradient-boosting bag blended with logistic
regression is used; in falling markets the model falls back to a
28-feature variant trained for that regime. Standard library only,
fully deterministic, and defensive: any malformed input yields an
empty ranking instead of a crash.
"""

import bisect
import json
import math
import os
import sys

D_GAIN = [1.0, 1.631, 2.131, 2.562, 2.948, 3.305, 3.638, 3.953, 4.254, 4.544]
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000


def is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def num_or_zero(value):
    return float(value) if is_num(value) else 0.0


def clamp(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def pop_sd(values):
    if not values:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def log_series(series):
    return [math.log(v + 1.0) for v in series]


def slope_ls(series):
    n = len(series)
    if n < 2:
        return 0.0
    ys = log_series(series)
    xbar = (n - 1) / 2.0
    ybar = mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - xbar
        num += dx * (y - ybar)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def r2_loglin(series):
    n = len(series)
    if n < 3:
        return 0.0
    ys = log_series(series)
    xbar = (n - 1) / 2.0
    ybar = mean(ys)
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - xbar
        num += dx * (y - ybar)
        den += dx * dx
    slope = num / den if den != 0.0 else 0.0
    intercept = ybar - slope * xbar
    ss_tot = sum((y - ybar) ** 2 for y in ys)
    if ss_tot <= 1e-12:
        return 0.0
    ss_res = sum((y - (intercept + slope * i)) ** 2 for i, y in enumerate(ys))
    return clamp(1.0 - ss_res / ss_tot, -1.0, 1.0)


def theil_sen(series):
    ys = log_series(series)
    slopes = []
    n = len(ys)
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    if not slopes:
        return 0.0
    return median(slopes)


def clean_series(raw):
    if not isinstance(raw, list):
        return []
    return [max(0.0, num_or_zero(item)) for item in raw]


def parse_days(game, series_len):
    raw = game.get("days_since_release")
    if is_num(raw):
        days = int(raw)
        if days > 0:
            return days
    return series_len


def build_record(game):
    series = clean_series(game.get("daily_visits"))
    days = parse_days(game, len(series))
    if 1 <= days < len(series):
        series = series[-days:]
    while len(series) > 1 and series[0] == 0.0:
        series = series[1:]

    n = len(series)
    visits = float(game["visits"])

    slope = slope_ls(series)
    slope7 = slope_ls(series[-7:])
    slope3 = slope_ls(series[-3:])
    level = 0.65 * mean(series[-3:]) + 0.35 * mean(series[-7:])
    med = median(series)
    peak = max(series) if series else 0.0
    last = series[-1] if series else 0.0
    if series:
        pidx = series.index(peak)
        peakpos = n - 1 - pidx
    else:
        pidx = 0
        peakpos = 0
    spike = 1.0 if (med > 0 and peak > 2.2 * med and last < 0.55 * peak) else 0.0
    if n >= 2:
        ups = sum(1 for i in range(1, n) if series[i] > series[i - 1]) / (n - 1)
    else:
        ups = 0.0
    diffs = [
        math.log(series[i] + 1.0) - math.log(series[i - 1] + 1.0)
        for i in range(1, n)
    ]
    if len(diffs) > 1:
        vol = pop_sd(diffs)
        if vol == 0.0:
            vol = 1.0
    else:
        vol = 0.0
    if n >= 7:
        rec_ratio = mean(series[-3:]) / (mean(series[-7:-3]) + 1.0)
    else:
        rec_ratio = 1.0
    favorites = num_or_zero(game.get("favorites"))
    fav_ratio = favorites / visits if visits > 0 else 0.0
    session = num_or_zero(game.get("avg_session_min"))

    r2 = r2_loglin(series)
    ts = theil_sen(series)
    postpeak = slope_ls(series[pidx:]) if (n - pidx) >= 2 else 0.0
    lo = max(0, pidx - 2)
    hi = min(n, pidx + 3)
    neigh = [series[k] for k in range(lo, hi) if k != pidx]
    if neigh:
        prominence = math.log((peak + 1.0) / (median(neigh) + 1.0))
    else:
        prominence = 0.0
    if peak > 0:
        decay_rate = math.log((mean(series[-3:]) + 1.0) / (peak + 1.0)) / max(peakpos, 1)
    else:
        decay_rate = 0.0
    if n >= 10:
        lvl5 = math.log((mean(series[-5:]) + 1.0) / (mean(series[-10:-5]) + 1.0))
    else:
        lvl5 = 0.0
    mindiff = min(diffs[-6:]) if diffs else 0.0
    cumshare = sum(series[-3:]) / (sum(series) + 1.0)
    zerofrac = sum(1 for v in series if v == 0.0) / max(n, 1)
    med3 = median(series[-3:])

    return {
        "id": game["id"],
        "visits": visits,
        "days": days,
        "n": n,
        "slope": slope,
        "slope7": slope7,
        "slope3": slope3,
        "level": level,
        "med": med,
        "med3": med3,
        "peak": peak,
        "last": last,
        "peakpos": peakpos,
        "spike": spike,
        "ups": ups,
        "vol": vol,
        "rec_ratio": rec_ratio,
        "fav_ratio": fav_ratio,
        "session": session,
        "r2": r2,
        "theil_sen": ts,
        "postpeak": postpeak,
        "prominence": prominence,
        "decay_rate": decay_rate,
        "lvl5": lvl5,
        "mindiff": mindiff,
        "cumshare": cumshare,
        "zerofrac": zerofrac,
    }


def parse_games(data):
    if isinstance(data, dict):
        games = data.get("games")
        if not isinstance(games, list):
            games = []
    elif isinstance(data, list):
        games = data
    else:
        games = []
    records = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or gid == "":
            continue
        if gid in seen:
            continue
        if not is_num(game.get("visits")):
            continue
        seen.add(gid)
        records.append(build_record(game))
    return records


def proj30(level, growth, decay):
    cur = level
    total = 0.0
    g = growth
    for _ in range(30):
        cur *= math.exp(g)
        total += cur
        g *= decay
    return total


def guard_finite(value):
    if math.isnan(value):
        return 0.0
    if math.isinf(value):
        return 1e6 if value > 0 else -1e6
    return value


def build_features(records, eligible, drift):
    n_elig = len(eligible)
    sorted_slope = sorted(r["slope"] for r in eligible)
    sorted_level = sorted(r["level"] for r in eligible)
    sorted_slope7 = sorted(r["slope7"] for r in eligible)

    prepared = []
    for rec in eligible:
        visits = rec["visits"]
        level = rec["level"]
        sticky = rec["sticky"]
        need = max(BREAKOUT_VISITS - visits, 1)
        need_rate = level / (need / 30.0)
        slc = clamp(rec["slope"], -0.10, 0.30)
        sl7c = clamp(rec["slope7"], -0.10, 0.30)
        sl3c = clamp(rec["slope3"], -0.15, 0.40)
        decay = clamp(0.90 + 0.045 * sticky, 0.80, 0.985)
        margin = math.log((proj30(level, slc + 0.5 * drift, decay) + 1.0) / need)
        margin7 = math.log((proj30(level, sl7c + 0.5 * drift, decay) + 1.0) / need)
        margin_flat = math.log((level * 30.0 + 1.0) / need)
        prepared.append(
            {
                "rec": rec,
                "need": need,
                "need_rate": need_rate,
                "slc": slc,
                "sl7c": sl7c,
                "sl3c": sl3c,
                "margin": margin,
                "margin7": margin7,
                "margin_flat": margin_flat,
            }
        )

    sorted_margin7 = sorted(p["margin7"] for p in prepared)
    sorted_sticky = sorted(p["rec"]["sticky"] for p in prepared)

    features = []
    for p in prepared:
        rec = p["rec"]
        slc = p["slc"]
        sl7c = p["sl7c"]
        sl3c = p["sl3c"]
        margin = p["margin"]
        margin7 = p["margin7"]
        sticky = rec["sticky"]
        favz = rec["favz"]
        sessz = rec["sessz"]
        days = rec["days"]
        peak = rec["peak"]
        young = 1.0 if days < 14 else 0.0
        pct_slope = bisect.bisect_right(sorted_slope, rec["slope"]) / n_elig
        pct_level = bisect.bisect_right(sorted_level, rec["level"]) / n_elig
        pct_slope7 = bisect.bisect_right(sorted_slope7, rec["slope7"]) / n_elig
        pct_margin7 = bisect.bisect_right(sorted_margin7, margin7) / n_elig
        pct_sticky = bisect.bisect_right(sorted_sticky, sticky) / n_elig

        base = [
            math.log(p["need_rate"] + 0.01),
            slc,
            slc - drift,
            sl7c,
            sticky,
            rec["spike"],
            rec["ups"],
            margin,
            math.log(rec["level"] + 1.0),
            min(60, days) / 60.0,
            drift,
            sl7c - slc,
            sl3c,
            math.log(rec["rec_ratio"] + 0.05),
            rec["vol"],
            favz,
            sessz,
            margin7,
            p["margin_flat"],
            pct_slope,
            pct_level,
            pct_slope7,
            rec["last"] / peak if peak > 0 else 0.0,
            rec["peakpos"] / 14.0,
            young,
            math.log(min(days, 365) + 1.0),
            slc * sticky,
            margin * sticky,
        ]

        g_req = math.log(max(p["need"], 1) / max(rec["level"] * 30.0, 1)) / 15.0
        tstat = clamp(slc * math.sqrt(max(rec["n"], 1)) / max(rec["vol"], 0.02), -5.0, 5.0)
        extra = [
            tstat,
            rec["r2"],
            clamp(rec["postpeak"], -0.3, 0.3),
            rec["prominence"],
            clamp(rec["decay_rate"], -1.0, 1.0),
            rec["lvl5"],
            sl3c - sl7c,
            sl7c - g_req,
            pct_margin7,
            pct_sticky,
            slc * favz,
            slc * sessz,
            drift * margin,
            drift * sl7c,
            young * sl7c,
            math.log(rec["med3"] + 1.0),
            clamp(rec["mindiff"], -1.0, 1.0),
            rec["cumshare"],
            rec["zerofrac"],
            math.log((rec["last"] + 1.0) / (rec["med"] + 1.0)),
            clamp(rec["theil_sen"], -0.10, 0.30),
            clamp(rec["theil_sen"] - drift, -0.2, 0.3),
        ]

        vec = [guard_finite(float(v)) for v in base + extra]
        features.append(vec)
    return features


def tree_value(node, x):
    while isinstance(node, list) and len(node) == 4:
        idx = node[0]
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= len(x):
            return 0.0
        threshold = node[1]
        if not is_num(threshold):
            return 0.0
        node = node[2] if x[idx] <= threshold else node[3]
    if isinstance(node, list) and len(node) == 1 and is_num(node[0]):
        return float(node[0])
    return 0.0


def rank_scores(scores):
    n = len(scores)
    order = sorted(range(n), key=lambda i: -scores[i])
    out = [0.0] * n
    for rank, idx in enumerate(order):
        out[idx] = 1.0 - rank / n
    return out


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def model_combined(model, features, blend_gbm, blend_log):
    """Blend GBM bag and logistic ranks; return (combined, final order).

    Each GBM seed contributes a rank score (1 - rank/n) and the bag value
    is their average. The bag values are then ranked once more into a
    bag rank score, matching how the logistic probabilities are ranked,
    and the two rank scores are blended. Ties keep the order in which
    games first appeared in the bag ranking.
    """
    n = len(features)
    if n == 0:
        return [], []
    base = float(model.get("gbm_base", 0.0))
    lr = float(model.get("gbm_lr", 0.07))
    seeds = model.get("gbm_trees") or []
    bag = [0.0] * n
    first_seed_pos = list(range(n))
    for seed_idx, trees in enumerate(seeds):
        totals = []
        for x in features:
            total = base + lr * sum(tree_value(tree, x) for tree in trees)
            totals.append(total)
        order = sorted(range(n), key=lambda i: -totals[i])
        if seed_idx == 0:
            for pos, idx in enumerate(order):
                first_seed_pos[idx] = pos
        for rank, idx in enumerate(order):
            bag[idx] += (1.0 - rank / n) / len(seeds)
    bag_order = sorted(range(n), key=lambda i: (-bag[i], first_seed_pos[i]))
    bag_rank = [0.0] * n
    bag_pos = [0] * n
    for pos, idx in enumerate(bag_order):
        bag_rank[idx] = 1.0 - pos / n
        bag_pos[idx] = pos
    log_w = model.get("log_w") or []
    log_mu = model.get("log_mu") or []
    log_sd = model.get("log_sd") or []
    log_probs = []
    for x in features:
        z = float(log_w[0]) if log_w else 0.0
        for j in range(len(x)):
            if j + 1 >= len(log_w) or j >= len(log_mu):
                break
            sd = float(log_sd[j]) if j < len(log_sd) else 1.0
            if sd == 0.0:
                sd = 1.0
            z += float(log_w[j + 1]) * (x[j] - float(log_mu[j])) / sd
        log_probs.append(sigmoid(clamp(z, -30.0, 30.0)))
    log_ranks = rank_scores(log_probs)
    combined = [blend_gbm * bag_rank[i] + blend_log * log_ranks[i] for i in range(n)]
    final_order = sorted(range(n), key=lambda i: (-combined[i], bag_pos[i]))
    return combined, final_order


def choose_length(combined, drift):
    if drift > 0.02:
        expected = 12
    elif drift > 0.002:
        expected = 7
    elif drift > -0.005:
        expected = 5
    else:
        expected = 3
    gain = 0.0
    best_len = 0
    best_value = 0.0
    limit = min(10, len(combined))
    for i in range(limit):
        gain += combined[i] / math.log2(i + 2)
        denom_idx = max(i + 1, min(expected, 10)) - 1
        value = gain / D_GAIN[denom_idx]
        if value > best_value:
            best_value = value
            best_len = i + 1
    return best_len


def compute_ranked(data, model):
    if not model:
        return []
    records = parse_games(data)
    if not records:
        return []

    big_slopes = [r["slope"] for r in records if r["visits"] >= ELIGIBLE_MAX_VISITS]
    drift = median(big_slopes) if big_slopes else 0.0
    zero_gate = float(model.get("zero_gate", -0.017))
    if drift < zero_gate:
        return []

    fav_values = [r["fav_ratio"] for r in records]
    sess_values = [r["session"] for r in records]
    fav_mu = mean(fav_values)
    sess_mu = mean(sess_values)
    fav_sd = pop_sd(fav_values) or 1.0
    sess_sd = pop_sd(sess_values) or 1.0
    for rec in records:
        rec["favz"] = (rec["fav_ratio"] - fav_mu) / fav_sd
        rec["sessz"] = (rec["session"] - sess_mu) / sess_sd
        rec["sticky"] = 0.5 * (rec["favz"] + rec["sessz"])

    eligible = [r for r in records if r["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []

    features = build_features(records, eligible, drift)
    threshold = float(model.get("regime_threshold", -0.0017))
    blend_gbm = float(model.get("blend_gbm", 0.75))
    blend_log = float(model.get("blend_log", 0.25))
    if drift > threshold:
        sub_model = model.get("v3") or {}
        vecs = features
    else:
        sub_model = model.get("v2") or {}
        vecs = [vec[:28] for vec in features]
    if not sub_model:
        return []

    if not sub_model:
        return []
    combined, order = model_combined(sub_model, vecs, blend_gbm, blend_log)
    ordered_scores = [combined[i] for i in order]
    best_len = choose_length(ordered_scores, drift)
    return [eligible[i]["id"] for i in order[:best_len]]


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_tree(node, n_features, depth=0):
    if depth > 64 or not isinstance(node, list):
        return False
    if len(node) == 1:
        return _is_finite_number(node[0])
    if len(node) != 4:
        return False
    feat_idx, threshold, left, right = node
    if not isinstance(feat_idx, int) or isinstance(feat_idx, bool):
        return False
    if not 0 <= feat_idx < n_features or not _is_finite_number(threshold):
        return False
    return _valid_tree(left, n_features, depth + 1) and _valid_tree(right, n_features, depth + 1)


def _valid_submodel(sub, n_features):
    if not isinstance(sub, dict):
        return False
    if not _is_finite_number(sub.get("gbm_base")) or not _is_finite_number(sub.get("gbm_lr")):
        return False
    log_w = sub.get("log_w")
    log_mu = sub.get("log_mu")
    log_sd = sub.get("log_sd")
    if not isinstance(log_w, list) or len(log_w) != n_features + 1:
        return False
    if not isinstance(log_mu, list) or len(log_mu) != n_features:
        return False
    if not isinstance(log_sd, list) or len(log_sd) != n_features:
        return False
    if not all(_is_finite_number(v) for v in log_w + log_mu + log_sd):
        return False
    seeds = sub.get("gbm_trees")
    if not isinstance(seeds, list) or not seeds:
        return False
    for trees in seeds:
        if not isinstance(trees, list) or not trees:
            return False
        if not all(_valid_tree(tree, n_features) for tree in trees):
            return False
    return True


def load_model():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(script_dir, "model.json"), "model.json"]
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8-sig") as handle:
                model = json.load(handle)
            if not isinstance(model, dict):
                continue
            for key in ("blend_gbm", "blend_log", "regime_threshold", "zero_gate"):
                if not _is_finite_number(model.get(key)):
                    return None
            if not _valid_submodel(model.get("v3"), 50):
                model["v3"] = {}
            if not _valid_submodel(model.get("v2"), 28):
                model["v2"] = {}
            return model
        except Exception:
            continue
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        return
    model = load_model()
    try:
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    except Exception:
        return
    for name in names:
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as handle:
                data = json.load(handle)
            ranked = compute_ranked(data, model)
        except Exception:
            ranked = []
        out_name = name[: -len(".in")] + ".out"
        try:
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"ranked": ranked}) + "\n")
        except Exception:
            continue


if __name__ == "__main__":
    main()
