"""Follow-up: validate GPU table-construction prototype and crossover.

This deliberately stays outside SGLang. The prototype preserves the existing
4x selection rule and table layout. It is not a production patch: it specializes
on padded batch/chunk bounds and repeats O(batch) prefix work per request.
"""
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("baseline", ROOT / "baseline.py")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


@triton.jit
def build_table(query, table, BATCH: tl.constexpr, B: tl.constexpr, CHUNKS: tl.constexpr):
    seq = tl.program_id(0)
    rows = tl.arange(0, B)
    starts = tl.load(query + rows, rows < BATCH, 0)
    ends = tl.load(query + rows + 1, rows < BATCH, 0)
    counts = tl.where(rows < BATCH, (ends - starts + 7) // 8, 0)
    offset = tl.sum(tl.where(rows < seq, counts, 0), 0)
    length = tl.load(query + seq + 1) - tl.load(query + seq)
    count = (length + 7) // 8
    chunks = tl.arange(0, CHUNKS)
    tl.store(table + (offset + chunks) * 2, seq, chunks < count)
    tl.store(table + (offset + chunks) * 2 + 1, chunks, chunks < count)


def gpu_table(case, force=False):
    lengths = case["seq_lens_cpu"]
    counts = [(n + 7) // 8 for n in lengths]
    total = sum(counts)
    maximum = max(counts)
    if not force and len(counts) * maximum <= 4 * total:
        return None
    table = torch.empty((total, 2), device="cuda", dtype=torch.int32)
    if total:
        build_table[(len(counts),)](case["query_start_loc"], table, len(counts),
                                  triton.next_power_of_2(len(counts)), triton.next_power_of_2(maximum))
    return table


def current_factory(module, case):
    backend = base.SimpleNamespace(forward_metadata=base.SimpleNamespace(conv_block_table=None, query_start_loc=case["query_start_loc"]),
                                   mis_metadata=None, device=torch.device("cuda"))
    batch = base.SimpleNamespace(forward_mode=1, tbo_parent_token_range=None, extend_seq_lens_cpu=case["seq_lens_cpu"])
    def call():
        module._init_prefill_conv_block_table(backend, batch)
        return backend.forward_metadata.conv_block_table
    return call


def completed_time(call, repeats=30):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    host, completed = [], []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        call()
        host.append((time.perf_counter_ns() - t) / 1000)
        torch.cuda.synchronize()
        completed.append((time.perf_counter_ns() - t) / 1000)
    return {"host_us": statistics.median(host), "completed_us": statistics.median(completed),
            "completed_p10_us": sorted(completed)[len(completed)//10], "completed_p90_us": sorted(completed)[len(completed)*9//10]}


def correctness(module):
    records = []
    rng = random.Random(8812)
    for batch in [1, 7, 8, 32, 127, 128]:
        for shape in range(4):
            lengths = [rng.randrange(0, 80) for _ in range(batch)]
            if shape % 2 == 0:
                lengths[-1] = 1025
            case = base.make_case(lengths, 512, torch.bfloat16)
            actual = gpu_table(case, force=True)
            expected = base.table_python(lengths)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            records.append({"batch": batch, "shape": shape, "lengths": lengths, "table_exact": True})
    for dtype in [torch.float16, torch.bfloat16]:
        for width in [2, 3, 4]:
            for mode in ["fresh", "continuation", "mixed"]:
                for pad in [False, True]:
                    case = base.make_case([1, 2, 3, 7, 8, 9, 1025], 512, dtype, mode, pad, width)
                    state = case["conv_states"].clone()
                    expected_table = base.table_python(case["seq_lens_cpu"])
                    expected = module.causal_conv1d_fn(**case, block_table=expected_table)
                    final = case["conv_states"].clone()
                    case["conv_states"].copy_(state)
                    actual_table = gpu_table(case, force=True)
                    torch.testing.assert_close(actual_table, expected_table, rtol=0, atol=0)
                    actual = module.causal_conv1d_fn(**case, block_table=actual_table)
                    start = 1 if pad else 0
                    torch.testing.assert_close(actual[:, start:], expected[:, start:], rtol=0, atol=0)
                    torch.testing.assert_close(case["conv_states"], final, rtol=0, atol=0)
                    records.append({"dtype": str(dtype), "width": width, "mode": mode, "pad": pad, "output_and_state_exact": True})
    base.write_json("prototype-correctness.json", records)
    base.log(f"Prototype correctness passed: {len(records)} cases")


def paired_stack(module, case, methods, layers=24, flush=False, rounds=4):
    # Independent per-layer buffers prevent accidental cross-layer L2 reuse.
    # All launches remain isolated conv calls; this still is not a model forward.
    cases = [base.make_case(case["seq_lens_cpu"], case["x"].shape[0], case["x"].dtype) for _ in range(layers)]
    cache_flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8) if flush else None
    def call(name):
        selected = methods[name]()
        for layer in cases:
            if cache_flush is not None:
                cache_flush.zero_()
            module.causal_conv1d_fn(**layer, block_table=selected)
    for name in methods:
        call(name)
    torch.cuda.synchronize()
    names = list(methods)
    rng = random.Random(3001)
    records = []
    for run in range(rounds):
        order = names[:]
        rng.shuffle(order)
        order += order[::-1]
        for name in order:
            samples = []
            for _ in range(12):
                t = time.perf_counter_ns()
                call(name)
                torch.cuda.synchronize()
                samples.append((time.perf_counter_ns() - t) / 1000)
            records.append({"round": run, "method": name, "median_us": statistics.median(samples),
                            "p10_us": sorted(samples)[1], "p90_us": sorted(samples)[10]})
    return {"layers": layers, "separate_layer_buffers": True, "flush_each_layer": flush,
            "records": records,
            "medians_us": {name: statistics.median([r["median_us"] for r in records if r["method"] == name]) for name in methods}}


def main():
    torch.manual_seed(1123)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    base.write_json("environment.json", {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
                                          "gpu": torch.cuda.get_device_name(), "source_commit": base.SHA, "scope": __doc__})
    module = base.load_source()
    base.check_correctness(module)
    correctness(module)
    rows = []
    for total, batch, kind in [(2048, 8, "moderate"), (2048, 8, "skewed"), (2048, 32, "skewed"),
                               (8192, 32, "moderate"), (8192, 32, "skewed"), (8192, 128, "skewed")]:
        case = base.make_case(base.lengths_for(total, batch, kind), 4096, torch.bfloat16)
        methods = {"rectangular": lambda: None, "current_cpu_table": current_factory(module, case), "prototype_gpu_table": lambda: gpu_table(case)}
        metadata = {name: completed_time(call) for name, call in methods.items()}
        hot = {}
        for name in ["rectangular", "current_cpu_table"]:
            table = methods[name]()
            hot[name] = {"hot": base.graph_time(lambda: module.causal_conv1d_fn(**case, block_table=table), repeats=100),
                         "cold": base.graph_time(lambda: module.causal_conv1d_fn(**case, block_table=table), cold=True, repeats=100)}
        row = {"total_tokens": total, "batch": batch, "kind": kind, "dim": 4096, "lengths": case["seq_lens_cpu"], "metadata": metadata,
               "gpu_time": hot, "stack": paired_stack(module, case, methods)}
        # One control with explicit flushes; timings include those flushes equally in every arm.
        if total == 2048 and batch == 8 and kind == "moderate":
            row["flush_control_stack"] = paired_stack(module, case, methods, flush=True, rounds=2)
        rows.append(row)
        base.write_json("followup-performance.json", rows)
        base.log(f"{total=} {batch=} {kind=}: metadata={metadata}; paired 24-call medians={row['stack']['medians_us']}")
    base.write_json("complete.json", {"finished": True, "source_commit": base.SHA})
    base.log("Follow-up complete")


if __name__ == "__main__":
    main()
