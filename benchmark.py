import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

from replay import MODEL_ALIAS, http_text, run_cell, save_json
from summarize import read_json, summarize
from workload import build_workload


ROOT = Path(__file__).resolve().parent


def schedule(config):
    if len(config["concurrency"]) != 2 or sorted(set(config["concurrency"])) != config["concurrency"]:
        raise ValueError("Specify two distinct concurrency levels in increasing order")
    if not 0 < config["concurrency"][0] < config["concurrency"][1] <= config["max_num_seqs"]:
        raise ValueError("Concurrency must fit within max_num_seqs")
    if config["rounds"] < 1 or config["requests"] < config["concurrency"][1]:
        raise ValueError("The batch must fill the higher concurrency level in every round")
    if config["output_tokens"] < 2:
        raise ValueError("Request at least two output tokens to measure ITL")
    if config["prompt_tokens"] + config["output_tokens"] > config["max_model_len"]:
        raise ValueError("The model length cannot fit the full request")
    cases = []
    rng = random.Random(config["seed"])
    for trial in range(1, config["rounds"] + 1):
        current = [
            dict(round=trial, load=load, concurrency=n, cache=mode,
                 directory=f"r{trial:02d}-{load}-c{n}-{mode}")
            for load in ("shared", "low") for n in config["concurrency"] for mode in ("off", "on")
        ]
        rng.shuffle(current)
        cases.extend(current)
    return cases


def prepare(config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer"], revision=config["tokenizer_revision"], use_fast=True,
        trust_remote_code=False,
    )
    if not tokenizer.is_fast:
        raise ValueError("The pinned workload requires a fast tokenizer")
    # Qwen's added IDs include control tokens beyond all_special_ids.
    excluded = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    normal_ids = [tid for tid in tokenizer.get_vocab().values() if tid not in excluded]
    workload = build_workload(config, normal_ids)
    frozen = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    workload["tokenizer"] = {
        "id": config["tokenizer"], "revision": config["tokenizer_revision"],
        "serialized_sha256": hashlib.sha256(frozen).hexdigest(),
        "implementation": type(tokenizer).__name__, "vocabulary_size": len(set(normal_ids)),
        "transformers": importlib.metadata.version("transformers"),
        "tokenizers": importlib.metadata.version("tokenizers"),
    }
    return workload


def preflight(config, root):
    evidence = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "entrypoint_argv": sys.argv,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    evidence_file = root / "environment.json"
    save_json(evidence_file, evidence)
    if platform.system() != "Linux":
        raise RuntimeError("The pinned CUDA vLLM profile requires Linux")
    nvidia = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free",
         "--format=csv"], check=True, text=True, capture_output=True,
    )
    (root / "nvidia-smi.csv").write_text(nvidia.stdout, encoding="utf-8")
    version = importlib.metadata.version("vllm")
    if version != config["vllm_version"]:
        raise RuntimeError(f"Expected vLLM {config['vllm_version']}, found {version}")
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], check=True, text=True, capture_output=True,
    )
    (root / "packages.txt").write_text(packages.stdout, encoding="utf-8")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one usable NVIDIA GPU with CUDA_VISIBLE_DEVICES")
    capability = torch.cuda.get_device_capability()
    if capability < (7, 5):
        raise RuntimeError(f"Compute capability {capability} is below this profile's minimum")
    # Execute a CUDA kernel and verify the result before labeling any run as GPU.
    cuda_result = (torch.ones(16, device="cuda", dtype=torch.float16) + 1).sum().item()
    if cuda_result != 32:
        raise RuntimeError(f"Unexpected FP16 CUDA preflight result {cuda_result}")
    evidence.update({
        "vllm": version, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "compute_capability": capability,
        "cuda_fp16_preflight": cuda_result,
        "attention_backend": "TRITON_ATTN_VLLM_V1" if capability < (8, 0) else "auto",
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in ROOT.glob("*.py")
        },
    })
    save_json(evidence_file, evidence)
    return evidence


def server_command(config, port, mode):
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", config["model"],
        "--served-model-name", MODEL_ALIAS, "--host", "127.0.0.1", "--port", str(port),
        "--revision", config["model_revision"], "--tokenizer", config["tokenizer"],
        "--tokenizer-revision", config["tokenizer_revision"],
        "--dtype", config["dtype"], "--kv-cache-dtype", "auto", "--seed", str(config["seed"]),
        "--block-size", str(config["block_size"]), "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
        "--max-model-len", str(config["max_model_len"]),
        "--max-num-seqs", str(config["max_num_seqs"]),
        "--max-num-batched-tokens", str(config["max_num_batched_tokens"]),
        "--generation-config", "vllm", "--enable-chunked-prefill", "--enforce-eager",
        "--enable-prefix-caching" if mode == "on" else "--no-enable-prefix-caching",
    ]


async def wait_ready(session, base, process, config, folder):
    deadline = time.monotonic() + config["startup_timeout_s"]
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with {process.returncode}. See server.log")
        try:
            await http_text(session, base, "/health")
            raw = await http_text(session, base, "/version")
        except (TimeoutError, aiohttp.ClientError):
            await asyncio.sleep(1)
            continue
        (folder / "server-version.json").write_text(raw, encoding="utf-8")
        if json.loads(raw).get("version") != config["vllm_version"]:
            raise RuntimeError("The running server version differs from the pinned version")
        return
    raise TimeoutError("vLLM did not become healthy. See server.log")


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


async def gpu_matrix(config, root, workload, evidence, cases):
    server_env = {
        "VLLM_USE_V1": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": str(config["seed"]),
    }
    if evidence["attention_backend"] != "auto":
        server_env["VLLM_ATTENTION_BACKEND"] = evidence["attention_backend"]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    environment.update(server_env)
    async with aiohttp.ClientSession(trust_env=False) as session:
        for case in cases:
            folder = root / case["directory"]
            folder.mkdir()
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            command = server_command(config, port, case["cache"])
            save_json(folder / "command.json", {"argv": command, "environment_overrides": server_env})
            shell_env = " ".join(f"{k}={shlex.quote(v)}" for k, v in server_env.items())
            (folder / "command.sh").write_text(f"{shell_env} {shlex.join(command)}\n", encoding="utf-8")
            base = f"http://127.0.0.1:{port}"
            status = {"status": "incomplete"}
            print(case["directory"], flush=True)
            try:
                with (folder / "server.log").open("wb") as log:
                    process = subprocess.Popen(
                        command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        await wait_ready(session, base, process, config, folder)
                        await run_cell(session, base, config, folder, workload, case["load"], case["concurrency"])
                        status["status"] = "complete"
                    finally:
                        stop_process(process)
            except (OSError, RuntimeError, ValueError, aiohttp.ClientError) as error:
                status = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                print(status["error"], file=sys.stderr, flush=True)
            finally:
                save_json(folder / "case-status.json", status)


def main():
    parser = argparse.ArgumentParser(description="Single-GPU vLLM KV/prefix cache benchmark")
    parser.add_argument("action", choices=("run", "prepare", "summarize"))
    parser.add_argument("--config", type=Path, default=ROOT / "benchmark.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "summarize":
        print(json.dumps(summarize(args.out), indent=2))
        return 0
    config = read_json(args.config)
    cases = schedule(config)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "config.json", config)
    if args.action == "prepare":
        save_json(args.out / "workload.json", prepare(config), pretty=False)
        return 0
    try:
        evidence = preflight(config, args.out)
        workload = prepare(config)
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        save_json(args.out / "preflight-failure.json", {"error": f"{type(error).__name__}: {error}"})
        print(f"Preflight failed: {error}", file=sys.stderr)
        return 1
    save_json(args.out / "workload.json", workload, pretty=False)
    save_json(args.out / "manifest.json", {"kind": "gpu", "config": config, "cases": cases})
    try:
        asyncio.run(gpu_matrix(config, args.out, workload, evidence, cases))
    finally:
        status = summarize(args.out)
    return 0 if status["ready_for_manual_gpu_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
