"""Source-isolated execution of pinned SGLang conv and metadata functions.

No model, scheduler, full SGLang import, or end-to-end serving claims.
Unmodified function bodies are extracted by AST source locations, preserving
Triton's inspectable source. Only the surrounding import/context is supplied.
"""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton

SHA = "f1016500efcd0f67f5be80ff87bdede6a4025447"
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = ROOT / "source"
RESULTS.mkdir(exist_ok=True)
SOURCE.mkdir(exist_ok=True)
PATHS = {
    "triton": "python/sglang/kernels/ops/mamba/causal_conv1d_triton.py",
    "metadata": "python/sglang/srt/layers/attention/linear/gdn_backend.py",
    "wrapper": "python/sglang/srt/layers/attention/mamba/causal_conv1d.py",
}


def write_json(name, value):
    (RESULTS / name).write_text(json.dumps(value, indent=2))


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def load_source():
    texts = {}
    manifest = {}
    for key, path in PATHS.items():
        data = urllib.request.urlopen(f"https://raw.githubusercontent.com/sgl-project/sglang/{SHA}/{path}", timeout=45).read()
        (SOURCE / f"upstream_{key}.py").write_bytes(data)
        texts[key] = data.decode()
        manifest[key] = {"path": path, "sha256": hashlib.sha256(data).hexdigest()}
    write_json("source-manifest.json", {"commit": SHA, "files": manifest, "scope": __doc__})
    prefix = """from typing import List, Optional, Union
from types import SimpleNamespace
import torch
import triton
import triton.language as tl
PAD_SLOT_ID = -1
CAUSAL_CONV1D_FWD_BLOCK_M = 8
_HAS_CONV1D_KERNEL = True
ForwardBatch = object
ForwardMode = SimpleNamespace(EXTEND=1, MIXED=2)
def is_cuda(): return True
def is_pin_memory_available(): return True
"""
    names = {
        "triton": ["_causal_conv1d_fwd_kernel", "_causal_conv1d_fn_triton"],
        "wrapper": ["causal_conv1d_fn"],
        "metadata": ["_init_prefill_conv_block_table"],
    }
    chunks = [prefix]
    import textwrap
    for key in ["triton", "wrapper", "metadata"]:
        text = texts[key]
        lines = text.splitlines(keepends=True)
        nodes = {n.name: n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)}
        for name in names[key]:
            node = nodes[name]
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            chunks.append(textwrap.dedent("".join(lines[start - 1:node.end_lineno])) + "\n")
    module_path = SOURCE / "isolated_functions.py"
    module_path.write_text("\n".join(chunks))
    spec = importlib.util.spec_from_file_location("isolated_sglang_conv", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def table_python(lengths):
    pairs = [(i, j) for i, n in enumerate(lengths) for j in range(triton.cdiv(n, 8))]
    return torch.tensor(pairs, dtype=torch.int32, device="cpu", pin_memory=True).to("cuda", non_blocking=True)


def lengths_for(total, batch, kind):
    if kind == "uniform":
        lengths = [total // batch] * batch
        lengths[-1] += total - sum(lengths)
    elif kind == "moderate":
        short = max(1, total // (batch * 2))
        lengths = [short] * (batch - 1) + [total - short * (batch - 1)]
    else:
        lengths = [1] * (batch - 1) + [total - batch + 1]
    return lengths


def make_case(lengths, dim, dtype, state_mode="mixed", pad=False, width=4):
    batch, total = len(lengths), sum(lengths)
    # This is the post-projection production layout: token-major then transpose.
    x = torch.randn(total, dim, device="cuda", dtype=dtype).T
    weight = torch.randn(dim, width, device="cuda", dtype=dtype) * 0.15
    bias = torch.randn(dim, device="cuda", dtype=dtype) * 0.1
    state = torch.randn(batch + 7, dim, width - 1, device="cuda", dtype=dtype)
    indices = torch.randperm(batch + 7, device="cuda")[:batch].to(torch.int32)
    if pad:
        indices[0] = -1
    initial = (torch.arange(batch, device="cuda") % 2 == 0)
    if state_mode == "fresh":
        initial.fill_(False)
    elif state_mode == "continuation":
        initial.fill_(True)
    starts = torch.tensor([0] + list(__import__("itertools").accumulate(lengths)), device="cuda", dtype=torch.int32)
    return dict(x=x, weight=weight, bias=bias, conv_states=state, cache_indices=indices,
                has_initial_state=initial, query_start_loc=starts, seq_lens_cpu=lengths)


def reference(case):
    x, w, b, state = [case[k] for k in ["x", "weight", "bias", "conv_states"]]
    output = torch.empty_like(x)
    final = state.clone()
    offset = 0
    width = w.shape[1]
    for i, length in enumerate(case["seq_lens_cpu"]):
        slot = int(case["cache_indices"][i])
        if slot == -1:
            offset += length
            continue
        prefix = state[slot] if bool(case["has_initial_state"][i]) else torch.zeros_like(state[slot])
        seq = torch.cat([prefix, x[:, offset:offset + length]], dim=1)
        conv = F.conv1d(seq.float().unsqueeze(0), w.float().unsqueeze(1), b.float(), groups=x.shape[0])
        output[:, offset:offset + length] = F.silu(conv.squeeze(0)).to(x.dtype)
        final[slot] = seq[:, -(width - 1):]
        offset += length
    return output, final


def check_correctness(module):
    records = []
    for dtype in [torch.float16, torch.bfloat16]:
        for width in [2, 3, 4]:
            for mode in ["fresh", "continuation", "mixed"]:
                for pad in [False, True]:
                    lengths = [1, 2, 3, 7, 8, 9, 67]
                    case = make_case(lengths, 512, dtype, mode, pad, width)
                    base = case["conv_states"].clone()
                    expected, expected_state = reference(case)
                    table = table_python(lengths)
                    values = []
                    mask = torch.ones(sum(lengths), device="cuda", dtype=torch.bool)
                    if pad:
                        mask[:lengths[0]] = False
                    for name, selected in [("rectangular", None), ("compact", table)]:
                        case["conv_states"].copy_(base)
                        actual = module.causal_conv1d_fn(**case, block_table=selected)
                        diff = (actual[:, mask].float() - expected[:, mask].float()).abs()
                        # BF16 rounding and FP32 summation can differ between conv1d and Triton.
                        torch.testing.assert_close(actual[:, mask], expected[:, mask], atol=0.008 if dtype == torch.bfloat16 else 0.001, rtol=0.02 if dtype == torch.bfloat16 else 0.003)
                        torch.testing.assert_close(case["conv_states"], expected_state, rtol=0, atol=0)
                        values.append(actual.clone())
                        records.append({"dtype": str(dtype), "width": width, "mode": mode, "pad": pad, "path": name, "max_abs_error": diff.max().item(), "state_exact": True})
                    torch.testing.assert_close(values[0][:, mask], values[1][:, mask], rtol=0, atol=0)
    write_json("correctness.json", records)
    log(f"Correctness passed: {len(records)} path cases, output/reference + entire state cache")


def graph_time(call, cold=False, repeats=40):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8) if cold else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        if flush is not None:
            flush.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000)
    return {"median_us": statistics.median(samples), "p10_us": sorted(samples)[len(samples)//10], "p90_us": sorted(samples)[len(samples)*9//10]}


def metadata_time(module, case, repeats=20):
    metadata = SimpleNamespace(conv_block_table=None, query_start_loc=case["query_start_loc"])
    backend = SimpleNamespace(forward_metadata=metadata, mis_metadata=None, device=torch.device("cuda"))
    forward_batch = SimpleNamespace(forward_mode=1, tbo_parent_token_range=None, extend_seq_lens_cpu=case["seq_lens_cpu"])
    run = lambda: module._init_prefill_conv_block_table(backend, forward_batch)
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    host, completed = [], []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        run()
        host.append((time.perf_counter_ns() - t) / 1000)
        torch.cuda.synchronize()
        completed.append((time.perf_counter_ns() - t) / 1000)
    return {"host_median_us": statistics.median(host), "completed_median_us": statistics.median(completed), "selected": metadata.conv_block_table is not None}, backend, forward_batch


def wrapper_time(module, case, table, repeats=20):
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        module.causal_conv1d_fn(**case, block_table=table)
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - t) / 1000)
    return statistics.median(samples)


def run_sweep(module):
    records = []
    for total, batch, dim in [(2048, 8, 4096), (2048, 32, 4096), (8192, 32, 4096), (8192, 128, 4096), (2048, 32, 8192)]:
        for kind in ["uniform", "moderate", "skewed"]:
            lengths = lengths_for(total, batch, kind)
            case = make_case(lengths, dim, torch.bfloat16)
            compact = table_python(lengths)
            nblocks = sum(triton.cdiv(n, 8) for n in lengths)
            rectangular = batch * triton.cdiv(max(lengths), 8)
            meta, backend, fb = metadata_time(module, case)
            row = {"total_tokens": total, "batch": batch, "dim": dim, "kind": kind, "lengths": lengths,
                   "compact_blocks": nblocks, "rectangular_blocks": rectangular, "block_ratio": rectangular/nblocks,
                   "metadata": meta, "kernel": {}, "wrapper_completed_us": {}}
            for name, table in [("rectangular", None), ("compact", compact)]:
                call = lambda table=table: module.causal_conv1d_fn(**case, block_table=table)
                row["kernel"][name] = {"hot": graph_time(call), "cold": graph_time(call, cold=True)}
                row["wrapper_completed_us"][name] = wrapper_time(module, case, table)
            # A direct sequential operator stack, sharing metadata once per forward.
            # Reuses buffers deliberately; this is not a model or realistic full-layer memory traffic.
            if kind == "skewed":
                def run_layers(use_metadata):
                    if use_metadata:
                        module._init_prefill_conv_block_table(backend, fb)
                        selected = backend.forward_metadata.conv_block_table
                    else:
                        selected = None
                    for _ in range(24):
                        module.causal_conv1d_fn(**case, block_table=selected)
                stack = {}
                for name, enabled in [("rectangular", False), ("current_metadata", True)]:
                    run_layers(enabled)
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(15):
                        t = time.perf_counter_ns()
                        run_layers(enabled)
                        torch.cuda.synchronize()
                        samples.append((time.perf_counter_ns() - t) / 1000)
                    stack[name] = statistics.median(samples)
                row["synthetic_24_call_stack_completed_us"] = stack
            records.append(row)
            write_json("performance.json", records)
            log(f"{total=} {batch=} {dim=} {kind}: ratio={row['block_ratio']:.1f}, metadata={meta}, GPU hot rect/compact={row['kernel']['rectangular']['hot']['median_us']:.2f}/{row['kernel']['compact']['hot']['median_us']:.2f} us")
    return records


def main():
    torch.manual_seed(83017)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    info = {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
            "python": sys.version, "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout,
            "source_commit": SHA, "scope": __doc__}
    write_json("environment.json", info)
    log(f"Environment: {info['gpu']}, torch {info['torch']}, triton {info['triton']}")
    module = load_source()
    check_correctness(module)
    run_sweep(module)
    write_json("complete.json", {"finished": True, "source_commit": SHA})
    log("Experiment complete")


if __name__ == "__main__":
    main()
