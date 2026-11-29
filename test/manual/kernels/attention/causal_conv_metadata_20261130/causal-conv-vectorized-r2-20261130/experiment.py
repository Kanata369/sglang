"""Compare eager list building, existing graph-path NumPy logic, GPU prototype.

No production changes. NumPy _write_pairs is extracted without editing from
the pinned GDN CUDA-graph metadata implementation. Allocation and pinned H2D
copy are included, so comparison does not require unsafe staging-buffer reuse.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
import urllib.request

# Match the minimal PyTorch image while recording this explicit dependency.
dependencies = Path(__file__).resolve().parent / "dependencies"
subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--target", str(dependencies), "numpy==2.2.6"], check=True)
sys.path.insert(0, str(dependencies))
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prototype", ROOT / "prototype.py")
proto = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proto
spec.loader.exec_module(proto)
base = proto.base


def vectorized_factory(case, write_pairs):
    def call():
        lens = np.asarray(case["seq_lens_cpu"], dtype=np.int64)
        counts = (lens + 7) // 8
        total = int(counts.sum())
        if len(counts) * int(counts.max()) <= 4 * total:
            return None
        host = np.empty(total * 2, dtype=np.int32)
        write_pairs(base.SimpleNamespace(host=host), o=0, counts=counts, rows=total, pad=(-1, 0))
        return torch.from_numpy(host.reshape(total, 2)).pin_memory().to("cuda", non_blocking=True)
    return call


def load_writer():
    path = "python/sglang/srt/layers/attention/linear/gdn_prefill_graph.py"
    data = urllib.request.urlopen(f"https://raw.githubusercontent.com/sgl-project/sglang/{base.SHA}/{path}", timeout=40).read()
    (base.SOURCE / "upstream_graph_metadata.py").write_bytes(data)
    text = data.decode()
    node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ClassDef) and n.name == "GDNPrefillGraphMetadata")
    node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "_write_pairs")
    definition = textwrap.dedent("".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno]))
    globals_ = {"np": np}
    exec(compile(definition, str(base.SOURCE / "upstream_graph_metadata.py"), "exec"), globals_)
    base.write_json("writer-manifest.json", {"path": path, "commit": base.SHA, "sha256": hashlib.sha256(data).hexdigest(), "function": "GDNPrefillGraphMetadata._write_pairs"})
    return globals_["_write_pairs"]


def main():
    torch.manual_seed(771)
    module = base.load_source()
    writer = load_writer()
    base.write_json("environment.json", {"torch": torch.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(), "source_commit": base.SHA, "scope": __doc__})
    rows = []
    checks = []
    for total, batch, kind in [(2048, 8, "moderate"), (2048, 32, "skewed"), (8192, 32, "moderate"), (8192, 128, "skewed")]:
        case = base.make_case(base.lengths_for(total, batch, kind), 4096, torch.bfloat16)
        methods = {"rectangular": lambda: None, "current_cpu_table": proto.current_factory(module, case),
                   "vectorized_cpu_table": vectorized_factory(case, writer), "prototype_gpu_table": lambda: proto.gpu_table(case)}
        expected_table = methods["current_cpu_table"]()
        expected_state = case["conv_states"].clone()
        expected_output = module.causal_conv1d_fn(**case, block_table=expected_table)
        final = case["conv_states"].clone()
        for name in ["vectorized_cpu_table", "prototype_gpu_table"]:
            table = methods[name]()
            torch.testing.assert_close(table, expected_table, rtol=0, atol=0)
            case["conv_states"].copy_(expected_state)
            actual = module.causal_conv1d_fn(**case, block_table=table)
            torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
            torch.testing.assert_close(case["conv_states"], final, rtol=0, atol=0)
            checks.append({"total_tokens": total, "batch": batch, "kind": kind, "method": name, "table_output_state_exact": True})
        row = {"total_tokens": total, "batch": batch, "kind": kind, "dim": 4096,
               "metadata": {name: proto.completed_time(call, repeats=100) for name, call in methods.items()},
               "stack": proto.paired_stack(module, case, methods, rounds=6)}
        rows.append(row)
        base.write_json("comparison.json", rows)
        base.write_json("correctness.json", checks)
        base.log(f"{total=} {batch=} {kind=}: metadata={row['metadata']}; stack={row['stack']['medians_us']}")
    base.write_json("complete.json", {"finished": True})
    base.log("Vectorized comparison complete")


if __name__ == "__main__":
    main()
