"""Verify archived evidence without importing benchmark code or using a GPU."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E2E = ROOT / "causal-conv-e2e-20261130"


def read_json(path):
    return json.loads(path.read_text())


def verify_files():
    manifest = read_json(ROOT / "ARCHIVE_MANIFEST.json")
    paths = {str(p.relative_to(ROOT)): p for p in ROOT.rglob("*") if p.is_file()}
    assert set(paths) - {"ARCHIVE_MANIFEST.json"} == set(manifest["sha256"])
    for name, expected in manifest["sha256"].items():
        path = paths[name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
        if path.suffix == ".json":
            read_json(path)
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=name)
    target = ROOT.parents[4] / "python/sglang/srt/layers/attention/linear/gdn_backend.py"
    assert target.read_bytes() == (E2E / "gdn_vectorized.py").read_bytes()
    pin = read_json(E2E / "patch-manifest.json")
    for filename, key in [("gdn_original.py", "original_sha256"),
                          ("gdn_vectorized.py", "vectorized_sha256")]:
        assert hashlib.sha256((E2E / filename).read_bytes()).hexdigest() == pin[key]
    return len(manifest["sha256"])


def verify_requests():
    results = E2E / "downloaded/results"
    complete = read_json(results / "complete.json")
    windows = read_json(results / "windows.json")
    parity = read_json(results / "output-parity.json")
    assert complete["finished"] and len(windows) == complete["windows"] == 120
    assert len(parity) == complete["parity_checks"] == 11552
    assert sum(p["same_tokens"] for p in parity) == complete["parity_equal"]
    assert len(list(results.glob("requests-*.json"))) == len(windows)
    count = tokens = 0
    for path in results.glob("requests-*.json"):
        for record in read_json(path):
            ident = record["id"]
            expected = 256 if ident.startswith("background-") else 64 if ident.startswith("injected-") else 32
            assert len(record["output_ids"]) == record["completion_tokens"] == expected
            assert 0 <= record["ttft_s"] <= record["latency_s"]
            count += 1
            tokens += expected
    assert count == 12160 and tokens == 614400
    missing = [w for w in windows if w["branch_calls"] == 0]
    assert len(missing) == 15
    assert {w["tag"] for w in missing} == {"05-eager_mixed-vectorized"}
    return count, tokens


def main():
    files = verify_files()
    requests, tokens = verify_requests()
    print(json.dumps({"verified_files": files, "measured_requests": requests,
                      "output_tokens": tokens, "runtime_matches_tested_candidate": True}, indent=2))


if __name__ == "__main__":
    main()
