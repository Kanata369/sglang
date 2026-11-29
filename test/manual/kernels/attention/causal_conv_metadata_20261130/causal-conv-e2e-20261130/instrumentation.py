# Appended identically to both arms only for this end-to-end experiment.
# Counters are dumped between timing windows via SIGUSR1, without GPU sync.
import atexit as _conv_bench_atexit
import json as _conv_bench_json
import os as _conv_bench_os
from pathlib import Path as _ConvBenchPath
import signal as _conv_bench_signal

_conv_bench_original = GDNAttnBackend._init_prefill_conv_block_table
_conv_bench_stats = {"pid": _conv_bench_os.getpid(), "calls": 0, "selected": 0, "samples": []}
_conv_bench_installed = False


def _conv_bench_dump(*args):
    tag = _conv_bench_os.environ["CONV_E2E_TAG"]
    path = _ConvBenchPath(f"/root/conv-lab/results/branch-{tag}-{_conv_bench_os.getpid()}.json")
    temp = path.with_suffix(".tmp")
    temp.write_text(_conv_bench_json.dumps(_conv_bench_stats))
    temp.replace(path)


def _conv_bench_wrapped(self, forward_batch):
    global _conv_bench_installed
    if not _conv_bench_installed:
        _conv_bench_stats["pid"] = _conv_bench_os.getpid()
        _conv_bench_signal.signal(_conv_bench_signal.SIGUSR1, _conv_bench_dump)
        _conv_bench_atexit.register(_conv_bench_dump)
        _conv_bench_dump()
        _conv_bench_installed = True
    _conv_bench_stats["calls"] += 1
    _conv_bench_original(self, forward_batch)
    table = self.forward_metadata.conv_block_table
    if table is not None:
        _conv_bench_stats["selected"] += 1
        if len(_conv_bench_stats["samples"]) < 16:
            lengths = forward_batch.extend_seq_lens_cpu
            _conv_bench_stats["samples"].append({"lengths": list(lengths), "blocks": table.shape[0]})


GDNAttnBackend._init_prefill_conv_block_table = _conv_bench_wrapped
