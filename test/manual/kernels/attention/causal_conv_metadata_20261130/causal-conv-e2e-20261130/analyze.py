"""Aggregate real serving windows without treating correlated requests as runs."""
import collections
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "downloaded/results"


def read(name):
    return json.loads((RESULTS / name).read_text())


def main():
    complete = read("complete.json")
    assert complete["finished"]
    windows = read("windows.json")
    parity = read("output-parity.json")
    grouped = collections.defaultdict(list)
    for row in windows:
        grouped[(row["mode"], row["workload"], row["variant"], row["tag"])].append(row)
    arms = []
    metrics = ["ttft_mean_ms", "ttft_median_ms", "ttft_p95_ms", "latency_mean_ms", "output_tokens_per_s", "requests_per_s", "duration_s"]
    for (mode, workload, variant, tag), rows in grouped.items():
        arms.append({"mode": mode, "workload": workload, "variant": variant, "tag": tag, "windows": len(rows),
                     "branch_calls": sum(r["branch_calls"] for r in rows),
                     "branch_selected": sum(r["branch_selected"] for r in rows),
                     "counter_windows": sum(r["branch_calls"] > 0 for r in rows),
                     "missing_counter_windows": sum(r["branch_calls"] == 0 for r in rows),
                     "medians": {metric: statistics.median(r["metrics"][metric] for r in rows) for metric in metrics},
                     "window_ranges": {metric: [min(r["metrics"][metric] for r in rows), max(r["metrics"][metric] for r in rows)] for metric in metrics}})
    comparisons = []
    for mode in sorted({a["mode"] for a in arms}):
        for workload in sorted({a["workload"] for a in arms if a["mode"] == mode}):
            variants = {}
            for variant in ["baseline", "vectorized"]:
                matching = [a for a in arms if a["mode"] == mode and a["workload"] == workload and a["variant"] == variant]
                variants[variant] = {"servers": len(matching), "measured_windows": sum(a["windows"] for a in matching),
                                     "branch_selected": sum(a["branch_selected"] for a in matching),
                                     "branch_calls": sum(a["branch_calls"] for a in matching),
                                     "counter_windows": sum(a["counter_windows"] for a in matching),
                                     "missing_counter_windows": sum(a["missing_counter_windows"] for a in matching),
                                     "metrics": {metric: statistics.mean(a["medians"][metric] for a in matching) for metric in metrics},
                                     "per_server": matching}
            for variant in variants.values():
                assert variant["servers"] == 2
                assert variant["measured_windows"] == 10
                variant["server_spread_pct"] = {}
                for metric in metrics:
                    values = [server["medians"][metric] for server in variant["per_server"]]
                    variant["server_spread_pct"][metric] = (max(values) - min(values)) / statistics.mean(values) * 100
            a = variants["baseline"]["metrics"]
            b = variants["vectorized"]["metrics"]
            comparisons.append({"mode": mode, "workload": workload, **variants,
                                "ttft_change_pct": (b["ttft_mean_ms"] / a["ttft_mean_ms"] - 1) * 100,
                                "throughput_change_pct": (b["output_tokens_per_s"] / a["output_tokens_per_s"] - 1) * 100,
                                "latency_change_pct": (b["latency_mean_ms"] / a["latency_mean_ms"] - 1) * 100})
    parity_groups = collections.defaultdict(lambda: {"comparisons": 0, "same_tokens": 0})
    for row in parity:
        variant = "vectorized" if row["tag"].endswith("vectorized") else "baseline"
        key = row["tag"].split("-", 1)[1].rsplit("-", 1)[0] + "/" + variant
        parity_groups[key]["comparisons"] += 1
        parity_groups[key]["same_tokens"] += int(row["same_tokens"])
    output = {"complete": complete, "comparisons": comparisons, "parity": dict(parity_groups), "arms": arms,
              "aggregation": "Median of five windows per fresh server, then mean across two servers per variant. A-B-B-A order per configuration. Requests within windows are not independent replicates."}
    (ROOT / "analysis.json").write_text(json.dumps(output, indent=2))
    print(json.dumps({"comparisons": [{k: r[k] for k in ["mode", "workload", "ttft_change_pct", "throughput_change_pct", "latency_change_pct"]} | {"baseline": r["baseline"]["metrics"], "vectorized": r["vectorized"]["metrics"], "selected_A": r["baseline"]["branch_selected"], "selected_B": r["vectorized"]["branch_selected"]} for r in comparisons], "parity": dict(parity_groups)}, indent=2))


if __name__ == "__main__":
    main()
