"""Real-weight HTTP serving A/B test of CPU vectorized conv metadata.

Both variants run the complete SGLang HTTP server on the same Pod/GPU.
Each configuration uses fresh servers in A-B-B-A order and identical prompts.
Client-side streaming timing includes HTTP, server tokenization, scheduling,
model execution, detokenization and response transport over localhost.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

import aiohttp
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = ROOT / "source"
RESULTS.mkdir(exist_ok=True)
SOURCE.mkdir(exist_ok=True)
BASE_URL = "http://127.0.0.1:30000"


def save(name, value):
    path = RESULTS / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def http_json(route):
    with urllib.request.urlopen(BASE_URL + route, timeout=15) as response:
        return json.load(response)


def checkpoint(tag):
    paths = list(RESULTS.glob(f"branch-{tag}-*.json"))
    for path in paths:
        data = json.loads(path.read_text())
        try:
            os.kill(data["pid"], signal.SIGUSR1)
        except ProcessLookupError:
            pass
    # Diagnostic work is outside timed windows.
    time.sleep(0.03)
    rows = [json.loads(p.read_text()) for p in paths]
    return {"calls": sum(x["calls"] for x in rows), "selected": sum(x["selected"] for x in rows), "processes": rows}


def percentile(values, q):
    return sorted(values)[min(len(values)-1, int((len(values)-1)*q))]


def summarize(records, duration):
    ttfts = [r["ttft_s"] * 1000 for r in records]
    latencies = [r["latency_s"] * 1000 for r in records]
    return {"requests": len(records), "duration_s": duration,
            "output_tokens": sum(r["completion_tokens"] for r in records),
            "output_tokens_per_s": sum(r["completion_tokens"] for r in records) / duration,
            "requests_per_s": len(records) / duration,
            "ttft_mean_ms": statistics.mean(ttfts), "ttft_median_ms": statistics.median(ttfts),
            "ttft_p95_ms": percentile(ttfts, .95), "ttft_p99_ms": percentile(ttfts, .99),
            "latency_mean_ms": statistics.mean(latencies), "latency_p95_ms": percentile(latencies, .95)}


def prompts(tokenizer):
    rng = random.Random(1407)
    vocabulary = "database inference queue kernel memory latency throughput state prefix request token scheduler batch cache network compute service".split()
    def build(target, index):
        content = f"Document {index}. Read the following technical notes and summarize the main observations.\n"
        content += " ".join(rng.choice(vocabulary) + str(rng.randrange(100)) for _ in range(target))
        ids = tokenizer.encode(content, add_special_tokens=False)[:max(8, target-30)]
        text = tokenizer.decode(ids)
        messages = [{"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return {"text": prompt, "expected_prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)), "id": f"p{target}-{index}"}
    lengths = [32, 64, 512, 2048, 4096]
    return {n: [build(n, i) for i in range(128)] for n in lengths}


async def request(session, semaphore, prompt, output_len, ident, first_event=None):
    async with semaphore:
        payload = {"text": prompt["text"], "stream": True,
                   "sampling_params": {"temperature": 0, "max_new_tokens": output_len, "ignore_eos": True}}
        start = time.perf_counter()
        ttft = None
        final = None
        output_ids = []
        async with session.post(BASE_URL + "/generate", json=payload) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:1500]}")
            async for line in response.content:
                line = line.strip()
                if not line or line == b"data: [DONE]":
                    continue
                if not line.startswith(b"data: "):
                    continue
                data = json.loads(line[6:])
                if "error" in data:
                    raise RuntimeError(str(data["error"]))
                meta = data.get("meta_info") or {}
                n = meta.get("completion_tokens", 0)
                if n and ttft is None:
                    ttft = time.perf_counter() - start
                    if first_event:
                        first_event.set()
                ids = data.get("output_ids", [])
                if len(ids) == n:
                    output_ids = ids
                elif len(output_ids) + len(ids) == n:
                    output_ids.extend(ids)
                final = data
        latency = time.perf_counter() - start
        if ttft is None or final is None:
            raise RuntimeError("No generated token in streaming response")
        meta = final["meta_info"]
        if meta["completion_tokens"] != output_len:
            raise RuntimeError(f"Unexpected output length: {meta['completion_tokens']} != {output_len}")
        if len(output_ids) != output_len:
            raise RuntimeError(f"Missing output token IDs: {len(output_ids)} != {output_len}")
        return {"id": ident, "prompt_id": prompt["id"], "prompt_tokens": meta.get("prompt_tokens"),
                "completion_tokens": meta["completion_tokens"], "ttft_s": ttft, "latency_s": latency,
                "output_ids": output_ids, "text_sha256": hashlib.sha256(final.get("text", "").encode()).hexdigest()}


async def run_workload(name, bank):
    connector = aiohttp.TCPConnector(limit=128)
    timeout = aiohttp.ClientTimeout(total=300)
    semaphore = asyncio.Semaphore(32)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        start = time.perf_counter()
        if name == "uniform":
            tasks = [asyncio.create_task(request(session, semaphore, bank[512][i], 32, f"uniform-{i}")) for i in range(96)]
        elif name == "ragged_prefill":
            tasks = [asyncio.create_task(request(session, semaphore, bank[2048 if i % 8 == 0 else 32][i], 32, f"ragged-{i}")) for i in range(128)]
        elif name == "decode_plus_prefill":
            events = [asyncio.Event() for _ in range(16)]
            tasks = [asyncio.create_task(request(session, semaphore, bank[64][i], 256, f"background-{i}", events[i])) for i in range(16)]
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in events)), 120)
            tasks += [asyncio.create_task(request(session, semaphore, bank[4096 if i % 8 == 0 else 32][i], 64, f"injected-{i}")) for i in range(64)]
        else:
            raise ValueError(name)
        records = await asyncio.gather(*tasks)
        duration = time.perf_counter() - start
    return records, summarize(records, duration)


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    # Ensure no scheduler children retain GPU allocations after a launcher exit.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def start_server(tag, variant, mode, model_path):
    args = [sys.executable, str(ROOT / "server_entry.py"), "--model-path", str(model_path),
            "--host", "127.0.0.1", "--port", "30000", "--dtype", "bfloat16",
            "--context-length", "16384", "--mem-fraction-static", "0.75",
            "--max-running-requests", "32", "--max-total-tokens", "65536", "--max-mamba-cache-size", "64",
            "--chunked-prefill-size", "4096", "--disable-radix-cache", "--random-seed", "20261130",
            "--cuda-graph-max-bs-decode", "32", "--stream-interval", "1", "--log-level", "warning"]
    if mode == "eager_mixed":
        args += ["--disable-prefill-cuda-graph", "--enable-mixed-chunk"]
    env = os.environ.copy()
    env.update(CONV_E2E_TAG=tag, CONV_E2E_VARIANT=variant)
    log_file = open(RESULTS / f"server-{tag}.log", "w")
    process = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    save(f"command-{tag}.json", {"args": args, "variant": variant, "mode": mode})
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server {tag} exited {process.returncode}: {(RESULTS / f'server-{tag}.log').read_text()[-5000:]}")
        try:
            info = http_json("/get_server_info")
            save(f"server-info-{tag}.json", info)
            log(f"Server ready: {tag}")
            return process
        except Exception:
            time.sleep(2)
    stop_server(process)
    raise RuntimeError(f"Server {tag} readiness deadline exceeded")


def main():
    pin = json.loads((ROOT / "model-pin.json").read_text())
    import sglang
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "sglang": sglang.__version__,
           "gpu": torch.cuda.get_device_name(), "python": sys.version,
           "nvidia_smi": subprocess.run(["nvidia-smi"], text=True, capture_output=True).stdout,
           "cpu": Path("/proc/cpuinfo").read_text(), "model": pin}
    save("environment.json", env)
    log(f"Downloading pinned real weights: {pin}")
    model_path = snapshot_download(repo_id=pin["model"], revision=pin["revision"], max_workers=8,
                                   ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*.gguf", "original/*"])
    save("model-files.json", {"path": model_path, "files": [{"name": str(p.relative_to(model_path)), "bytes": p.stat().st_size} for p in Path(model_path).rglob("*") if p.is_file()]})
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    bank = prompts(tokenizer)
    save("prompts.json", {str(n): rows for n, rows in bank.items()})
    # Validate CLI names against this exact image before spending time on model startup.
    help_result = subprocess.run([sys.executable, "-m", "sglang.launch_server", "--help"], capture_output=True, text=True, timeout=120)
    (RESULTS / "server-help.txt").write_text(help_result.stdout + help_result.stderr)
    if help_result.returncode:
        raise RuntimeError("Server CLI import failed")
    all_windows = []
    references = {}
    parity = []
    arm_index = 0
    for mode in ["default", "eager_mixed"]:
        for variant in ["baseline", "vectorized", "vectorized", "baseline"]:
            tag = f"{arm_index:02d}-{mode}-{variant}"
            arm_index += 1
            process = start_server(tag, variant, mode, model_path)
            try:
                # Warm each actual request shape and all involved kernels before measuring.
                for workload in ["uniform", "ragged_prefill", "decode_plus_prefill"]:
                    records, metrics = asyncio.run(run_workload(workload, bank))
                    save(f"warmup-{tag}-{workload}.json", {"metrics": metrics})
                for repeat in range(5):
                    order = ["uniform", "ragged_prefill", "decode_plus_prefill"]
                    random.Random(900 + repeat).shuffle(order)
                    for workload in order:
                        before = checkpoint(tag)
                        records, metrics = asyncio.run(run_workload(workload, bank))
                        after = checkpoint(tag)
                        window = {"tag": tag, "variant": variant, "mode": mode, "workload": workload, "repeat": repeat,
                                  "metrics": metrics, "branch_calls": after["calls"] - before["calls"],
                                  "branch_selected": after["selected"] - before["selected"]}
                        all_windows.append(window)
                        for record in records:
                            key = (mode, workload, record["id"])
                            ids = record["output_ids"]
                            if key not in references:
                                references[key] = ids
                            else:
                                parity.append({"tag": tag, "workload": workload, "repeat": repeat, "id": record["id"],
                                               "same_tokens": ids == references[key]})
                        save(f"requests-{tag}-{workload}-{repeat}.json", records)
                        save("windows.json", all_windows)
                        save("output-parity.json", parity)
                        log(f"{tag} {workload} repeat={repeat}: TTFT={metrics['ttft_mean_ms']:.2f}ms, throughput={metrics['output_tokens_per_s']:.1f} tok/s, selected={window['branch_selected']}/{window['branch_calls']}")
                save(f"branch-final-{tag}.json", checkpoint(tag))
            finally:
                stop_server(process)
    save("complete.json", {"finished": True, "windows": len(all_windows), "parity_checks": len(parity),
                           "parity_equal": sum(p["same_tokens"] for p in parity)})
    log("End-to-end experiment complete")


if __name__ == "__main__":
    main()
