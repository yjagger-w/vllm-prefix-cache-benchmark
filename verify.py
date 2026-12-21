"""Check the published T4 timings and prefix counters with Python 3.12."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return row["directory"], row["phase"]


def main():
    times = defaultdict(list)
    for row in rows("ttft.csv"):
        times[key(row)].append(float(row["first_token_seconds"]) * 1000)
    counters = {key(r): r for r in rows("counters.csv")}
    summary = {key(r): r for r in rows("summary.csv")
               if r["phase"] in ("cold-start", "warm-fresh", "exact-repeat")}
    if len(times) != 72 or times.keys() != counters.keys() or times.keys() != summary.keys():
        raise ValueError("Incomplete matrix")

    p95s = defaultdict(list)
    for case, row in summary.items():
        if len(times[case]) != 128 or int(row["successful"]) != 128:
            raise ValueError(case)
        p95 = statistics.quantiles(times[case], n=100, method="inclusive")[94]
        c = counters[case]
        hits = float(c["hits_after"]) - float(c["hits_before"])
        queries = float(c["queries_after"]) - float(c["queries_before"])
        if (not math.isclose(p95, float(row["ttft_p95_ms"]), abs_tol=1e-8)
                or hits != float(row["prefix_hit_tokens"])
                or queries != float(row["prefix_queried_tokens"])
                or (queries and hits / queries != float(row["prefix_hit_rate"]))
                or (not queries and row["prefix_hit_rate"])):
            raise ValueError(case)
        if row["phase"] == "warm-fresh" and row["concurrency"] == "8":
            p95s[row["load"], row["cache"]].append(p95)
            if row["cache"] == "on":
                expected = 114688 if row["load"] == "shared" else 0
                if hits != expected or queries != 131072:
                    raise ValueError(case)
    print("Verified 72 timed batches and 9,216 first-token observations.")
    for label, values in sorted(p95s.items()):
        if len(values) != 3:
            raise ValueError(label)
        print(*label, f"warm-fresh C8 median P95 = {statistics.median(values):.2f} ms")


if __name__ == "__main__":
    main()
