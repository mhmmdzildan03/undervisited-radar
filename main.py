#!/usr/bin/env python3
"""Undervisited Radar: rank small games most likely to break out.

Reads one JSON snapshot of game records per input file and writes a
ranked shortlist of game ids (games under 25,000 visits) that are most
likely to pass 100,000 visits within 30 days.

Model: a logistic regression over 18 per-game momentum/quality
features, plus a platform-drift calibration layer. The median growth
of every game in the snapshot estimates how many breakouts the week
contains; the per-game probabilities are rescaled to that total and
the output length (0..10) is chosen to maximise the expected score,
so a dead week correctly yields an empty list.
"""
import json
import math
import os
import sys

# Fitted model constants (logistic regression on the practice snapshots).
W = [-0.921132, 0.274696, 0.436623, 0.234936, -0.894512, 0.26148, 0.449747, -1.48763, -0.395023, 0.00880624, -1.36057, -0.430624, 0.92185, 2.11479, -0.667982, 1.87242, -0.374963, -0.771468]
B = -5.49617            # bias
MU = [3.50054, 0.0524672, 2.15799, 13.8987, 1.55164, 1.0811, 1.47545, 0.123526, -0.0676974, 2.80075, 0.721317, 2.06839, 0.351745, 2.05313, 3.86433, 4.28865, 110.045, 2.00853]
SD = [0.571093, 0.029847, 0.614314, 7.74814, 0.686942, 1.93133, 2.42192, 0.204319, 2.47157, 2.47043, 0.765757, 4.02776, 0.266428, 0.68228, 0.542417, 0.798603, 208.904, 0.652415]
CAL_A = 3.50376         # lam_hat = CAL_A + CAL_B * drift
CAL_B = 42.8749
# Practice drifts separate cleanly: no-breakout weeks sit at or below
# -0.09, quiet weeks at -0.035 or above. A drift under this threshold
# marks a dead week regardless of the fitted count, so answer empty.
DEAD_DRIFT = -0.055

WTS = [1.0 / math.log2(i + 2) for i in range(10)]  # rank weights


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _features(g):
    d = [float(x) for x in (g.get("daily_visits") or [0])]
    n = len(d)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    half = max(n // 2, 1)
    m_all = _mean(d)
    m_f7 = _mean(d[:half])
    m_l7 = _mean(d[half:]) if n > half else m_all
    m_f3 = _mean(d[:3])
    m_l3 = _mean(d[-3:])
    mid = d[3:11] if n >= 4 else d
    m_mid = _mean(mid)
    # least-squares slope of log1p(daily) against day index
    if n > 1:
        ld = [math.log1p(x) for x in d]
        xm = (n - 1) / 2.0
        ym = _mean(ld)
        num = sum((i - xm) * (y - ym) for i, y in enumerate(ld))
        den = sum((i - xm) ** 2 for i in range(n))
        slope = num / den if den else 0.0
    else:
        slope = 0.0
    var = _mean([(x - m_all) ** 2 for x in d])
    growth7 = math.log((m_l7 + 1.0) / (m_f7 + 1.0))
    r = math.exp(max(-0.11, min(0.14, slope)))
    if abs(r - 1.0) > 1e-9:
        proj = visits + m_l7 * r * (1.0 - r ** 30) / (1.0 - r)
    else:
        proj = visits + 30.0 * m_l7
    feats = [
        math.log10(visits + 1.0),
        fav / max(visits, 1.0),
        math.log10(fav + 1.0),
        float(g.get("avg_session_min") or 0.0),
        math.log10(max(float(g.get("days_since_release") or 1), 1.0)),
        growth7,
        math.log((m_l3 + 1.0) / (m_f3 + 1.0)),
        slope,
        math.log((m_l3 + 1.0) / (m_mid + 1.0)) - math.log((m_mid + 1.0) / (m_f3 + 1.0)),
        max(d) / (m_all + 1.0),
        math.sqrt(var) / (m_all + 1.0),
        float(sum(1 for x in d if x == 0.0)),
        sum(d[-3:]) / max(sum(d), 1.0),
        math.log10(d[-1] + 1.0),
        math.log10(visits + 30.0 * m_l7 + 1.0),
        math.log10(max(proj, 0.0) + 1.0),
        (100000.0 - visits) / max(30.0 * m_l7, 1.0),
        math.log10(m_l7 + 1.0),
    ]
    return feats, growth7


def _median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def _poisson_pmf(lam):
    pmf = [math.exp(-lam)]
    for t in range(1, 26):
        pmf.append(pmf[-1] * lam / t)
    tot = sum(pmf)
    return [p / tot for p in pmf]


def rank_snapshot(snap):
    games = snap.get("games") or []
    growths = []
    elig = []  # (id, raw_prob)
    for g in games:
        feats, growth7 = _features(g)
        growths.append(growth7)
        if float(g.get("visits") or 0) >= 25000:
            continue
        z = B
        for j in range(18):
            z += W[j] * (feats[j] - MU[j]) / SD[j]
        z = max(-30.0, min(30.0, z))
        elig.append((str(g.get("id")), 1.0 / (1.0 + math.exp(-z))))
    if not elig:
        return []
    drift = _median(growths)
    if drift < DEAD_DRIFT:
        return []
    lam = max(CAL_A + CAL_B * drift, 0.0)
    if lam <= 0.0:
        return []
    raw_sum = sum(p for _, p in elig)
    if raw_sum <= 0.0:
        return []
    scale = lam / raw_sum
    probs = [(gid, p * scale) for gid, p in elig]
    probs.sort(key=lambda t: (-t[1], t[0]))
    lam_tot = sum(p for _, p in probs)
    log_p_empty = sum(math.log1p(-min(p, 0.999999)) for _, p in probs)
    p_empty = math.exp(log_p_empty)
    pmf = _poisson_pmf(lam_tot)
    # ideal[k] = E[sum of WTS over max(k, min(T,10)) ranks]
    best_k, best_e = 0, p_empty
    gains = 0.0
    for k in range(1, min(10, len(probs)) + 1):
        gains += probs[k - 1][1] * WTS[k - 1]
        ideal = 0.0
        for t in range(26):
            m = max(k, min(t, 10))
            ideal += pmf[t] * sum(WTS[:m])
        e = (1.0 - p_empty) * gains / ideal if ideal > 0 else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [gid for gid, _ in probs[:best_k]]


def solve_text(text):
    snap = json.loads(text)
    return json.dumps({"ranked": rank_snapshot(snap)})


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as f:
            out = solve_text(f.read())
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(out + "\n")
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                out = solve_text(f.read())
            stem = name[:-3]
            with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
                f.write(out + "\n")
        return 0
    data = sys.stdin.read()
    if data.strip():
        sys.stdout.write(solve_text(data) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
