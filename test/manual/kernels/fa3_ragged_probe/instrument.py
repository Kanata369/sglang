"""Insert or remove the DSpark and FA3 observation points in a test checkout."""

import argparse
import difflib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SRT = Path("python/sglang/srt")
VERIFY = SRT / "speculative/dspark_components/dspark_verify.py"
FA = SRT / "layers/attention/flashattention_backend.py"
MODULE = SRT / "cause_probe.py"


def insert(source, marker, block, after=""):
    start = source.index(after) if after else 0
    index = source.index(marker, start)
    if not after and source.count(marker) != 1:
        raise ValueError(f"Ambiguous marker {marker!r}")
    return source[:index] + block + source[index:]


def instrument(path, source):
    if "cause_probe" in source:
        raise ValueError(f"{path} already contains probe code")
    if path == VERIFY:
        source = insert(
            source,
            "        target_verify = self._run_ragged(",
            """        from sglang.srt import cause_probe

        _trace = cause_probe.begin(batch, layout, ragged_window)
""",
        )
        return insert(
            source,
            "        logits_output.next_token_logits = strided_logits",
            """        cause_probe.end(
            _trace, strided_logits, bs, stride, target_verify.can_run_cuda_graph
        )
""",
        )
    source = insert(
        source,
        "                result = self.flash_attn_with_kvcache(",
        """                _probe = (
                    ver == 3 and forward_batch.forward_mode.is_target_verify()
                    and cu_seqlens_q is not None
                )
                if _probe:
                    from sglang.srt import cause_probe

                    cause_probe.capture(
                        q.shape[0], layer.layer_id, key_cache, value_cache,
                        page_table, cache_seqlens, cu_seqlens_q,
                        self.req_to_token, max_seqlen_q,
                    )
                    _fa_out = cause_probe.before(
                        q, _fa_out, cu_seqlens_q, layer.layer_id, forward_num_splits
                    )
""",
        after="if forward_max_seqlen_k is not None:",
    )
    return insert(
        source,
        "            if return_lse and not use_cascade_attn:",
        """                if _probe:
                    cause_probe.after(_fa_out, cu_seqlens_q, layer.layer_id, result)

""",
        after="cause_probe.before(",
    )


def patch():
    # Generate against HEAD so removal never needs a backup of the user's files.
    for path in (VERIFY, FA, MODULE):
        if path == MODULE:
            old = ""
            new = (HERE / path.name).read_text()
        else:
            old = subprocess.check_output(
                ["git", "show", f"HEAD:{path.as_posix()}"], cwd=ROOT, text=True
            )
            new = instrument(path, old)
        compile(new, str(path), "exec")
        yield from difflib.unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            "/dev/null" if path == MODULE else "a/" + path.as_posix(),
            "b/" + path.as_posix(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["apply", "remove", "check"])
    args = parser.parse_args()
    flags = {"apply": [], "remove": ["--reverse"], "check": ["--check"]}[args.action]
    subprocess.run(
        ["git", "apply", *flags, "-"],
        cwd=ROOT,
        input="".join(patch()),
        text=True,
        check=True,
    )
