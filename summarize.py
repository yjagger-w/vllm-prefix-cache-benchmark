import csv
import json
import math
from pathlib import Path

from replay import delta, parse_metrics, save_json


TIMED_PHASES = ("cold-start", "warm-fresh", "exact-repeat")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = p * (len(ordered) - 1)
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def summarize_phase(folder):
    client = read_json(folder / "client.json")
    phase = read_json(folder / "phase.json")
    before, after = [
        parse_metrics((folder / f"metrics-{name}.prom").read_text(encoding="utf-8"))
        for name in ("before", "after")
    ]
    samples = read_json(folder / "metrics-samples.json")
    good = [r for r in client["requests"] if r["error"] is None]
    ttft = [r["token_event_times_s"][0] * 1000 for r in good]
    # Only single-token events support per-token timings. Coalesced SSE
    # events are still counted in throughput, and reported separately.
    single = [r for r in good if len(r["token_event_times_s"]) == len(r["output_token_ids"])]
    itl = [
        (later - earlier) * 1000
        for request in single
        for earlier, later in zip(request["token_event_times_s"], request["token_event_times_s"][1:])
    ]
    output_count = sum(len(r["output_token_ids"]) for r in good)
    hits = delta(before, after, "hits")
    queries = delta(before, after, "queries")
    queue_s = delta(before, after, "queue_seconds")
    queue_n = delta(before, after, "queue_count")
    points = [s["values"] for s in samples if "values" in s]
    usage = [s["kv_usage"] for s in points if "kv_usage" in s]
    waiting = [s["waiting"] for s in points if "waiting" in s]
    timestamps = [s["time_s"] for s in samples]
    return {
        "phase": phase["phase"],
        "scheduled": client["scheduled"],
        "successful": len(good),
        "failed": client["scheduled"] - len(good),
        "finish_length": sum(r["finish_reason"] == "length" for r in good),
        "output_tokens": output_count,
        "elapsed_s": client["elapsed_s"],
        "ttft_p50_ms": percentile(ttft, .50),
        "ttft_p95_ms": percentile(ttft, .95),
        "itl_p95_ms": percentile(itl, .95),
        "itl_samples": len(itl),
        "coalesced_requests": len(good) - len(single),
        "output_tokens_per_s": output_count / client["elapsed_s"] if client["elapsed_s"] > 0 else None,
        "prefix_hit_tokens": hits,
        "prefix_queried_tokens": queries,
        "prefix_hit_rate": hits / queries if queries and hits is not None and hits <= queries else None,
        "kv_usage_sampled_peak_pct": 100 * max(usage) if usage else None,
        "kv_usage_samples": len(usage),
        "sample_interval_target_s": phase["sample_interval_target_s"],
        "sample_max_gap_s": max((b - a for a, b in zip(timestamps, timestamps[1:])), default=None),
        "metrics_sample_errors": len(samples) - len(points),
        "sampled_peak_waiting": max(waiting, default=None),
        "mean_server_queue_ms": queue_s * 1000 / queue_n if queue_n and queue_s is not None else None,
        "preemptions": delta(before, after, "preemptions"),
        "server_counters_reconciled": phase["server_counters_reconciled"],
    }


def write_csv(path, rows):
    fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def variability(comparisons):
    fields = ("ttft_p95_ms_delta", "itl_p95_ms_delta", "output_tokens_per_s_delta",
              "kv_usage_sampled_peak_pct_delta")
    groups = {}
    for row in comparisons:
        key = row["load"], row["concurrency"], row["phase"]
        groups.setdefault(key, []).append(row)
    for (load, concurrency, phase), rows in sorted(groups.items()):
        for field in fields:
            values = [r[field] for r in rows if r[field] is not None]
            yield {
                "load": load, "concurrency": concurrency, "phase": phase, "metric": field,
                "rounds": len(values), "min": min(values, default=None),
                "median": percentile(values, .5), "max": max(values, default=None),
            }


def summarize(root: Path):
    manifest = read_json(root / "manifest.json")
    rows, failures, comparisons, smoke_differences, errors, controls = [], [], [], [], [], []
    cells = {}
    for case in manifest["cases"]:
        directory = root / case["directory"]
        key = case["round"], case["load"], case["concurrency"], case["cache"]
        cases_phases = cells[key] = {}
        for client_file in sorted(directory.glob("*/client.json")):
            for request in read_json(client_file)["requests"]:
                if request["error"]:
                    failures.append({
                        **case, "phase": client_file.parent.name, "id": request["id"],
                        "error": request["error"], "finish_reason": request["finish_reason"],
                    })
        for phase_file in sorted(directory.glob("*/phase.json")):
            summary = summarize_phase(phase_file.parent)
            cases_phases[summary["phase"]] = summary
            rows.append({**case, **summary})
        status = directory / "case-status.json"
        if not status.exists() or read_json(status).get("status") != "complete":
            errors.append({"case": case, "status": read_json(status) if status.exists() else "missing"})

    for case in (c for c in manifest["cases"] if c["cache"] == "off"):
        group = case["round"], case["load"], case["concurrency"]
        off, on = cells[(*group, "off")], cells[(*group, "on")]
        for phase in TIMED_PHASES:
            if phase not in off or phase not in on:
                continue
            comparison = {"round": group[0], "load": group[1], "concurrency": group[2], "phase": phase}
            for field in (
                "ttft_p50_ms", "ttft_p95_ms", "itl_p95_ms", "output_tokens_per_s",
                "prefix_hit_rate", "kv_usage_sampled_peak_pct", "mean_server_queue_ms",
            ):
                baseline, treatment = off[phase][field], on[phase][field]
                comparison[f"{field}_off"] = baseline
                comparison[f"{field}_on"] = treatment
                comparison[f"{field}_delta"] = (
                    treatment - baseline if baseline is not None and treatment is not None else None
                )
            comparisons.append(comparison)
        if "smoke" not in off or "smoke" not in on:
            continue
        by_cache = {}
        for mode in ("off", "on"):
            matching = next(c for c in manifest["cases"] if (
                c["round"], c["load"], c["concurrency"], c["cache"]
            ) == (*group, mode))
            raw = read_json(root / matching["directory"] / "smoke" / "client.json")
            by_cache[mode] = {r["id"]: r for r in raw["requests"]}
        for request_id, baseline in by_cache["off"].items():
            treatment = by_cache["on"].get(request_id)
            if not treatment or any(baseline[f] != treatment[f] for f in ("output_token_ids", "output_text")):
                smoke_differences.append({
                    "group": group, "id": request_id, "off": baseline, "on": treatment,
                })

    for cycle in range(1, manifest["config"]["rounds"] + 1):
        for parallelism in manifest["config"]["concurrency"]:
            shared = cells[(cycle, "shared", parallelism, "on")].get("warm-fresh", {})
            low = cells[(cycle, "low", parallelism, "on")].get("warm-fresh", {})
            shared_rate, low_rate = shared.get("prefix_hit_rate"), low.get("prefix_hit_rate")
            controls.append({
                "round": cycle, "concurrency": parallelism, "shared": shared_rate, "low": low_rate,
                "passed": shared_rate is not None and low_rate is not None
                and shared_rate >= 0.5 and low_rate <= 0.01,
            })

    timed = [row for row in rows if row["phase"] in TIMED_PHASES]
    ready = (
        manifest["kind"] == "gpu" and not errors and not failures and not smoke_differences
        and len(timed) == len(manifest["cases"]) * len(TIMED_PHASES)
        and all(c["passed"] for c in controls)
        and all(r["server_counters_reconciled"] and r["itl_samples"] and r["kv_usage_samples"] for r in timed)
        and manifest["config"]["requests"] >= 100 and manifest["config"]["rounds"] >= 3
    )
    status = {
        "kind": manifest["kind"],
        "complete_cases": len(manifest["cases"]) - len(errors),
        "expected_cases": len(manifest["cases"]),
        "smoke_differences": len(smoke_differences),
        "request_failures": len(failures),
        "ready_for_manual_gpu_acceptance": bool(ready),
        "warm_fresh_prefix_controls": controls,
        "failed_cases": errors,
    }
    write_csv(root / "summary.csv", rows)
    write_csv(root / "paired.csv", comparisons)
    write_csv(root / "variability.csv", list(variability(comparisons)))
    save_json(root / "failures.json", failures)
    save_json(root / "smoke-differences.json", smoke_differences)
    save_json(root / "status.json", status)
    return status
