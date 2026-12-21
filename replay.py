import asyncio
import json
import math
import re
import time

import aiohttp


MODEL_ALIAS = "kv-cache-bench"
METRICS = {
    "queries": "vllm:prefix_cache_queries_total",
    "hits": "vllm:prefix_cache_hits_total",
    "kv_usage": "vllm:kv_cache_usage_perc",
    "waiting": "vllm:num_requests_waiting",
    "running": "vllm:num_requests_running",
    "preemptions": "vllm:num_preemptions_total",
    "generated": "vllm:generation_tokens_total",
    "finished": "vllm:request_success_total",
    "queue_seconds": "vllm:request_queue_time_seconds_sum",
    "queue_count": "vllm:request_queue_time_seconds_count",
}
METRIC_NAMES = {name: key for key, name in METRICS.items()}
METRIC_LINE = re.compile(r"^([^\s{]+)(?:\{.*\})?\s+(\S+)(?:\s+.*)?$")


def save_json(path, value, *, pretty=True):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
        stream.write("\n")


def parse_metrics(exposition):
    result = {}
    for line in exposition.splitlines():
        if line.startswith("#") or not (match := METRIC_LINE.fullmatch(line)):
            continue
        name, raw = match.groups()
        if name in METRIC_NAMES and math.isfinite(value := float(raw)):
            key = METRIC_NAMES[name]
            result[key] = result.get(key, 0) + value
    return result


def delta(before, after, key):
    if key in before and key in after and after[key] >= before[key]:
        return after[key] - before[key]
    return None


async def http_text(session, base, path):
    async with session.get(base + path, timeout=aiohttp.ClientTimeout(total=3)) as response:
        response.raise_for_status()
        return await response.text()


async def sse_data(stream):
    lines = []
    async for line in stream:
        line = line.rstrip(b"\r\n")
        if not line:
            if lines:
                yield b"\n".join(lines).decode("utf-8")
                lines.clear()
        elif line.startswith(b"data:"):
            value = line[5:]
            lines.append(value[1:] if value.startswith(b" ") else value)


async def generate(session, base, config, entry, started):
    payload = {
        "model": MODEL_ALIAS,
        "prompt": entry["prompt"],
        "add_special_tokens": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "temperature": 0,
        "seed": config["seed"],
        "ignore_eos": True,
        "max_tokens": config["output_tokens"],
    }
    sent = time.perf_counter()
    output = {
        "id": entry["id"], "sent_s": sent - started, "events": [],
        "output_token_ids": [], "output_text": "", "token_event_times_s": [],
        "usage": None, "finish_reason": None, "prompt_ids_match": False,
        "http_status": None, "done": False, "error": None,
    }
    try:
        async with session.post(
            base + "/v1/completions", json=payload,
            timeout=aiohttp.ClientTimeout(total=config["request_timeout_s"]),
        ) as response:
            output["http_status"] = response.status
            if response.status != 200:
                raise ValueError((await response.text())[:4096])
            if response.content_type != "text/event-stream":
                raise ValueError(f"Unexpected content type {response.content_type}")
            async for data in sse_data(response.content):
                elapsed = time.perf_counter() - sent
                output["events"].append([elapsed, data])
                if data == "[DONE]":
                    output["done"] = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                if event.get("usage") is not None:
                    output["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    prompt_ids = choice.get("prompt_token_ids")
                    if prompt_ids is not None:
                        if prompt_ids != payload["prompt"]:
                            raise ValueError("Server prompt IDs differ from the input")
                        output["prompt_ids_match"] = True
                    token_ids = choice.get("token_ids")
                    if token_ids:
                        output["output_token_ids"].extend(token_ids)
                        output["token_event_times_s"].append(elapsed)
                    output["output_text"] += choice.get("text") or ""
                    if choice.get("finish_reason") is not None:
                        output["finish_reason"] = choice["finish_reason"]
        if not output["done"] or not output["prompt_ids_match"]:
            raise ValueError("Incomplete stream or missing server echo of prompt IDs")
        usage = output["usage"] or {}
        if usage.get("prompt_tokens") != len(entry["prompt"]):
            raise ValueError("Prompt usage disagrees with the exact input length")
        if (
            usage.get("completion_tokens") != len(output["output_token_ids"])
            or len(output["output_token_ids"]) != config["output_tokens"]
            or output["finish_reason"] != "length"
        ):
            raise ValueError("Output count, usage or finish reason differs from the protocol")
    except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError) as error:
        output["error"] = f"{type(error).__name__}: {error}"
    output["completed_s"] = time.perf_counter() - started
    return output


async def sample_metrics(session, base, stop, started, interval):
    samples = []
    while not stop.is_set():
        began = time.perf_counter()
        try:
            values = parse_metrics(await http_text(session, base, "/metrics"))
            samples.append({"time_s": time.perf_counter() - started, "values": values})
        except (aiohttp.ClientError, TimeoutError, ValueError) as error:
            samples.append({"time_s": time.perf_counter() - started,
                            "error": f"{type(error).__name__}: {error}"})
        try:
            await asyncio.wait_for(stop.wait(), max(0, interval - (time.perf_counter() - began)))
        except TimeoutError:
            pass
    return samples


async def run_phase(session, base, config, directory, name, entries, concurrency):
    directory.mkdir()
    before_text = await http_text(session, base, "/metrics")
    (directory / "metrics-before.prom").write_text(before_text, encoding="utf-8", newline="\n")
    before = parse_metrics(before_text)
    stop = asyncio.Event()
    started = time.perf_counter()
    sampler = asyncio.create_task(sample_metrics(
        session, base, stop, started, config["metrics_interval_s"],
    ))
    results = [None] * len(entries)
    queue = iter(enumerate(entries))

    async def worker():
        for index, entry in queue:
            results[index] = await generate(session, base, config, entry, started)

    try:
        await asyncio.gather(*(worker() for _ in range(min(concurrency, len(entries)))))
    finally:
        stop.set()
        save_json(directory / "metrics-samples.json", await sampler)
        save_json(directory / "client.json", {
            "scheduled": len(entries),
            "elapsed_s": max((r["completed_s"] for r in results if r), default=0),
            "requests": [r for r in results if r],
        }, pretty=False)

    # The final SSE can reach the client before the engine's counter update.
    successful = sum(result["error"] is None for result in results)
    output_tokens = sum(len(result["output_token_ids"]) for result in results if not result["error"])
    deadline = time.perf_counter() + 5
    while True:
        after_text = await http_text(session, base, "/metrics")
        after = parse_metrics(after_text)
        settled = (
            successful == len(entries)
            and delta(before, after, "finished") == successful
            and delta(before, after, "generated") == output_tokens
            and after.get("running") == after.get("waiting") == 0
        )
        if settled or time.perf_counter() >= deadline:
            break
        await asyncio.sleep(0.1)
    (directory / "metrics-after.prom").write_text(after_text, encoding="utf-8", newline="\n")
    save_json(directory / "phase.json", {
        "phase": name, "concurrency": concurrency, "server_counters_reconciled": settled,
        "sample_interval_target_s": config["metrics_interval_s"],
    })
    if not settled:
        failures = [f"{r['id']} {r['error']}" for r in results if r["error"]]
        raise RuntimeError(f"{name}: server counters/requests did not reconcile. {failures[:3]}")
    return results


async def run_cell(session, base, config, folder, workloads, label, concurrency):
    groups = workloads["workloads"][label]
    phases = (
        ("warmup", workloads["warmup"], concurrency),
        ("cold-start", groups["cold"], concurrency),
        ("prefix-prefill", groups["prefill"], 1),
        ("warm-fresh", groups["hot"], concurrency),
        ("exact-repeat", groups["hot"], concurrency),
        ("smoke", workloads["smoke"], 1),
    )
    for phase, entries, parallelism in phases:
        await run_phase(session, base, config, folder / phase, phase, entries, parallelism)
