import math

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def normal_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def two_proportion_p(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return 1.0 if se == 0 else 2 * normal_sf(abs(k1 / n1 - k2 / n2) / se)


def mh_risk_difference(tables):
    num = weight = var = 0.0
    for a, n1, c, n2 in tables:
        total = n1 + n2
        if n1 == 0 or n2 == 0:
            continue
        num += (a * n2 - c * n1) / total
        weight += n1 * n2 / total
        var += (a * (n1 - a) * n2 ** 3 + c * (n2 - c) * n1 ** 3) / (n1 * n2 * total ** 2)
    rd = num / weight
    se = math.sqrt(var) / weight
    return rd, se


def risk_difference_ci(tables, z=1.96):
    rd, se = mh_risk_difference(tables)
    return rd, rd - z * se, rd + z * se


def cmh(tables):
    diff = var = 0.0
    for a, n1, c, n2 in tables:
        total = n1 + n2
        m1 = a + c
        if total < 2:
            continue
        diff += a - n1 * m1 / total
        var += n1 * n2 * m1 * (total - m1) / (total ** 2 * (total - 1))
    if var == 0:
        return 0.0, 1.0
    stat = diff ** 2 / var
    return stat, math.erfc(math.sqrt(stat / 2))


def mh_odds_ratio(tables):
    num = sum(a * (n2 - c) / (n1 + n2) for a, n1, c, n2 in tables)
    den = sum((n1 - a) * c / (n1 + n2) for a, n1, c, n2 in tables)
    return float("inf") if den == 0 else num / den


def binom_pmf(n):
    return [math.comb(n, k) * 0.5 ** n for k in range(n + 1)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    pmf = binom_pmf(n)
    return min(1.0, 2 * sum(pmf[: min(b, c) + 1]))


def paired(first, second):
    keys = sorted(set(first) & set(second))
    x = np.array([int(bool(first[k])) for k in keys])
    y = np.array([int(bool(second[k])) for k in keys])
    b = int(np.sum((x == 1) & (y == 0)))
    c = int(np.sum((x == 0) & (y == 1)))
    both = int(np.sum((x == 1) & (y == 1)))
    phi = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    return {"pairs": len(keys), "both": both, "first_only": b, "second_only": c, "phi": phi,
            "odds_ratio": float("inf") if c == 0 else b / c, "p": mcnemar_exact(b, c)}


def hypergeom_pmf(total, marked, drawn):
    low, high = max(0, drawn - (total - marked)), min(drawn, marked)
    denom = math.comb(total, drawn)
    return low, [math.comb(marked, k) * math.comb(total - marked, drawn - k) / denom for k in range(low, high + 1)]


def permutation_exact(tables):
    offset, dist = 0, np.array([1.0])
    observed = 0
    for a, n1, c, n2 in tables:
        low, pmf = hypergeom_pmf(n1 + n2, a + c, n1)
        offset += low
        dist = np.convolve(dist, pmf)
        observed += a
    support = offset + np.arange(len(dist))
    mean = float((support * dist).sum())
    extreme = np.abs(support - mean) >= abs(observed - mean) - 1e-9
    return min(1.0, float(dist[extreme].sum()))


def cluster_bootstrap(clusters, draws=10000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    data = np.array([[a, n1, c, n2] for a, n1, c, n2 in clusters], dtype=float)
    picks = rng.integers(0, len(data), size=(draws, len(data)))
    sums = data[picks].sum(axis=1)
    diffs = sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3]
    tail = (1 - level) / 2
    return float(np.quantile(diffs, tail)), float(np.quantile(diffs, 1 - tail))


def tost(rd, se, margin):
    if se == 0:
        return 0.0 if abs(rd) < margin else 1.0
    return max(normal_sf((rd + margin) / se), normal_sf((margin - rd) / se))


def non_inferiority(rd, se, margin):
    return normal_sf((rd + margin) / se) if se else float(rd <= -margin)


def non_superiority(rd, se, margin):
    return normal_sf((margin - rd) / se) if se else float(rd >= margin)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def spearman(x, y):
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="stable")
        out = np.empty(len(values))
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
                j += 1
            out[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        return out

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def upper_bound_zero(n, level=0.95):
    return 1 - (1 - level) ** (1 / n)
