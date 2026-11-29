"""Prepare the exact production-module patch outside the user's checkout."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
original = (ROOT / "upstream/gdn_backend.py").read_text()
old = """        pairs = [
            (seq, block)
            for seq, count in enumerate(block_counts)
            for block in range(count)
        ]
        metadata.conv_block_table = torch.tensor(
            pairs, dtype=torch.int32, device="cpu", pin_memory=is_pin_memory_available()
        ).to(self.device, non_blocking=True)
"""
new = """        counts = np.asarray(block_counts, dtype=np.int64)
        num_blocks = int(counts.sum())
        pairs = np.empty((num_blocks, 2), dtype=np.int32)
        pairs[:, 0] = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        pairs[:, 1] = np.arange(num_blocks, dtype=np.int32) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        host_table = torch.from_numpy(pairs)
        if is_pin_memory_available():
            host_table = host_table.pin_memory()
        metadata.conv_block_table = host_table.to(self.device, non_blocking=True)
"""
assert original.count(old) == 1
patched = original.replace("import msgspec\n", "import msgspec\nimport numpy as np\n", 1).replace(old, new)
ast.parse(patched)
(ROOT / "gdn_original.py").write_text(original)
(ROOT / "gdn_vectorized.py").write_text(patched)
(ROOT / "cpu_table.patch").write_text("".join(difflib.unified_diff(original.splitlines(keepends=True), patched.splitlines(keepends=True), fromfile="a/python/sglang/srt/layers/attention/linear/gdn_backend.py", tofile="b/python/sglang/srt/layers/attention/linear/gdn_backend.py")))
(ROOT / "patch-manifest.json").write_text(json.dumps({"original_sha256": hashlib.sha256(original.encode()).hexdigest(), "vectorized_sha256": hashlib.sha256(patched.encode()).hexdigest()}, indent=2))
shutil.copyfile(ROOT.parent / "causal-conv-20261130/remote_watchdog.py", ROOT / "remote_watchdog.py")
print("Prepared baseline and production-module patch")
