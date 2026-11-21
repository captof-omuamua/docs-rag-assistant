"""GPU power log. Two commands:

  power_log.py sample --out power.csv            # run next to a job; stop with Ctrl-C
  power_log.py summarize --csv power.csv --start T0 --end T1 --answers N [--idle-start --idle-end]

T0, T1 are Unix times (seconds). Energy = area under the power curve (trapezoid rule).
"""

import argparse
import subprocess
from datetime import datetime

QUERY = "timestamp,power.draw,memory.used"


def parse_samples(lines) -> list[tuple[float, float, float]]:
    """Lines like "2026/11/21 10:55:01.123, 45.12, 3001" -> sorted (epoch s, watts, MiB).

    Rows that do not parse (a header, "[N/A]", a cut-off last line) are skipped.
    """
    out = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            t = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append((t, float(parts[1]), float(parts[2])))
        except ValueError:
            continue
    return sorted(out)


def _power_at(s, i, t):
    """Power at time t on the straight line between samples i and i+1."""
    (t0, p0, _), (t1, p1, _) = s[i], s[i + 1]
    return p0 if t1 == t0 else p0 + (p1 - p0) * (t - t0) / (t1 - t0)


def joules(samples, start: float, end: float) -> float:
    """Energy in joules over [start, end]: trapezoids, with the window edges interpolated."""
    total = 0.0
    for i in range(len(samples) - 1):
        a, b = max(samples[i][0], start), min(samples[i + 1][0], end)
        if b <= a:
            continue
        total += (_power_at(samples, i, a) + _power_at(samples, i, b)) / 2 * (b - a)
    return total


def peak_memory(samples, start: float, end: float) -> float:
    vals = [m for t, _, m in samples if start <= t <= end]
    return max(vals) if vals else 0.0


def summarize(samples, start, end, answers, idle=None) -> dict:
    """Totals for the window; with idle=(start, end) also the same above the idle power."""
    j = joules(samples, start, end)
    secs = end - start
    res = {
        "joules": j,
        "mean_watts": j / secs,
        "joules_per_answer": j / answers,
        "peak_memory_mib": peak_memory(samples, start, end),
    }
    if idle:
        idle_w = joules(samples, *idle) / (idle[1] - idle[0])
        above = j - idle_w * secs
        res.update(
            idle_watts=idle_w,
            joules_above_idle=above,
            mean_watts_above_idle=above / secs,
            joules_per_answer_above_idle=above / answers,
        )
    return res


def sample(out_path: str) -> None:
    cmd = ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits", "-lms", "200"]
    with open(out_path, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f)
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()  # Ctrl-C is the normal way to stop


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    m = sub.add_parser("summarize")
    m.add_argument("--csv", required=True)
    m.add_argument("--start", type=float, required=True)
    m.add_argument("--end", type=float, required=True)
    m.add_argument("--answers", type=int, required=True)
    m.add_argument("--idle-start", type=float)
    m.add_argument("--idle-end", type=float)
    a = ap.parse_args()

    if a.cmd == "sample":
        sample(a.out)
        return
    with open(a.csv) as f:
        samples = parse_samples(f)
    idle = (a.idle_start, a.idle_end) if a.idle_start and a.idle_end else None
    for k, v in summarize(samples, a.start, a.end, a.answers, idle).items():
        print(f"{k}: {v:.2f}")


if __name__ == "__main__":
    main()
