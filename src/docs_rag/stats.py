"""Small statistics helpers for comparing runs. Standard library only."""

import math


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (fractions, not percent).

    Better than the plain +-z*sqrt(p(1-p)/n) when n is small or p is near 0 or 1.
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    b and c are the discordant pairs (A right and B wrong, A wrong and B right). Under "no
    difference" each discordant pair is a fair coin, so we sum a Binomial(b+c, 0.5) tail.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: list[float], p: float) -> float:
    """p-th percentile (0-100) with linear interpolation between sorted values."""
    if not values:
        raise ValueError("percentile of an empty list")
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def paired_counts(rows_a: list[dict], rows_b: list[dict]) -> tuple[int, int, int, int]:
    """(both correct, A only, B only, neither), matched by id; ids missing in one are skipped."""
    b_ok = {r["id"]: r["grade"] == "correct" for r in rows_b}
    both = a_only = b_only = neither = 0
    for r in rows_a:
        if r["id"] not in b_ok:
            continue
        a_right, b_right = r["grade"] == "correct", b_ok[r["id"]]
        both += a_right and b_right
        a_only += a_right and not b_right
        b_only += b_right and not a_right
        neither += not a_right and not b_right
    return both, a_only, b_only, neither
