"""Build per-rank masks from paired captures at the same verify step."""

import argparse

import torch


def masks(positive, negative):
    meta = positive["meta"]
    if meta != negative["meta"] or positive["post"].shape != negative["post"].shape:
        raise ValueError("Capture inputs or shapes differ")
    live = sum(meta["lens"])
    missed = (positive["post"] == 19) & (negative["post"] == -23)
    missed[:, live:] = False
    control = ~missed
    control[:, live:] = False
    return {"live": missed, "control": control}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int)
    parser.add_argument("prefix", type=int)
    args = parser.parse_args()
    captures = [
        torch.load(
            f"{tag}-{args.rank}-{args.prefix}.pt", map_location="cpu", weights_only=True
        )
        for tag in ("pos", "neg")
    ]
    result = masks(*captures)
    print("Missed live elements per layer", result["live"].flatten(1).sum(1).tolist())
    torch.save(result, f"masks-{args.rank}.pt")
