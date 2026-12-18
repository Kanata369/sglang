"""Local DSpark compact verify experiment. Use only with isolated test batches."""

import json
import re
from pathlib import Path

import torch

stores = {}


def capture(tier, layer, k, v, table, sl, cu, rt, m):
    if cu.numel() == 5:
        stores.setdefault(tier, {})[layer] = (k, v, table, sl, cu, rt, m)


def begin(batch, layout, w):
    if not Path("control.json").exists():
        return
    cfg = json.loads(Path("control.json").read_text())
    for name in ("tag", "load"):
        if not re.fullmatch(
            r"[a-zA-Z0-9_-]+", cfg.get(name, "" if name == "tag" else "unused")
        ):
            raise ValueError("Use a simple run label")
    rank = torch.distributed.get_rank()
    lens = layout.verify_lens.tolist()
    prefix = batch.seq_lens.tolist()
    tier = layout.graph_num_tokens
    pool = batch.req_pool_indices.tolist()
    locs = w.verify_cache_loc.tolist()
    store = stores.get(tier, {})
    obs = {
        "tag": cfg["tag"],
        "rank": rank,
        "tier": tier,
        "prefix": prefix,
        "lens": lens,
        "pool": pool,
        "locs": locs,
        "ids": w.verify_ids.tolist(),
        "positions": w.positions.tolist(),
        "keys": list(stores),
    }
    saves = []
    if store and len(lens) == 4:
        k, _v, _pt, _sl, _cu, rt, m = store[min(store)]
        start = prefix[-1] + lens[-1]
        pad = tier - sum(lens)
        active = set(
            torch.cat([rt[r, : p + n] for r, p, n in zip(pool, prefix, lens)]).tolist()
        )
        obs["layers"] = sorted(store)
        slots = rt[pool[-1], start : start + pad + 1].tolist()
        obs.update(m=m, start=start, slots=slots, page=k.size(1))
        assert k.size(1) == 1

        def cell(t, s):
            return t[s, 0]

        def snapshot(s):
            if s <= 0 or s >= k.size(0):
                return
            vals = torch.stack(
                [torch.stack([cell(t, s) for t in store[j][:2]]) for j in sorted(store)]
            )
            return [
                torch.isnan(vals).flatten(2).sum(-1).tolist(),
                vals.abs().flatten(2).amax(-1).float().tolist(),
            ]

        obs["pre"] = [snapshot(s) for s in slots[:-1]]
        arm(cfg, obs)
        if (
            cfg.get("kind")
            and pad > 0
            and cfg.get("at") == prefix[-1]
            and cfg.get("rank", rank) == rank
        ):
            for idx in sorted(set(cfg.get("idx", range(pad)))):
                if not 0 <= idx < pad:
                    continue
                s = slots[idx]
                if s <= 0 or s >= k.size(0) or s in locs or s in active:
                    continue
                obs.setdefault("edited", []).append(s)
                for layer in sorted(store):
                    if cfg.get("layer", layer) != layer:
                        continue
                    for kind, t in zip("kv", store[layer][:2]):
                        if kind in cfg.get("kind", ""):
                            value = cell(t, s)
                            saves.append((value, value.clone()))
                            if cfg.get("nan_only"):
                                value.masked_fill_(value.isnan(), 0.0)
                            else:
                                value.fill_(float(cfg.get("value", 0)))
        obs["writes"] = len(saves)
    return cfg, obs, saves


def end(state, x, bs, stride, cg):
    if not state:
        return
    cfg, o, saves = state
    store = stores.get(o["tier"], {})
    if store:
        _k, _v, pt, sl, cu, _rt, _m = store[min(store)]
        o.update(sl=sl.tolist(), cu=cu.tolist())
        if "start" in o:
            j = o["start"]
            o["actual"] = pt[3, j : j + len(o["slots"])].tolist()
    for val, bak in saves:
        val.copy_(bak)
    o["graph"] = bool(cg)
    inspectbuf(cfg, o)
    xx = x[: bs * stride].reshape(bs, stride, -1)
    scores, ids = xx.topk(3, dim=-1)
    o.update(
        scores=scores.float().tolist(),
        tops=ids.tolist(),
        finite=xx.isfinite().all(-1).tolist(),
    )
    with open("trace" + str(o["rank"]) + ".jsonl", "a") as f:
        print(json.dumps(o), file=f)


# Allocate side buffers at warmup and reuse them during capture.
bufs = {}


def before(q, out, cu, layer, splits):
    if cu.numel() != 5:
        return out
    if out is None:
        out = torch.empty_like(q)
    key = (len(q), layer)
    if key not in bufs:
        bufs[key] = (
            torch.empty_like(out),
            torch.empty_like(out),
            torch.zeros_like(out),
            torch.zeros_like(out, dtype=torch.bool),
            splits,
        )
    pre, _post, pattern, flag, _ = bufs[key]
    pre.copy_(out)
    torch.where(flag, pattern, out, out=out)
    return out


def after(out, cu, layer, ret):
    if cu.numel() != 5:
        return
    if isinstance(ret, tuple):
        ret = ret[0]
    assert out.data_ptr() == ret.data_ptr()
    bufs[len(out), layer][1].copy_(ret)


def arm(cfg, o):
    if "start" not in o:
        return
    selected = (
        cfg.get("at") == o["prefix"][-1] and cfg.get("rank", o["rank"]) == o["rank"]
    )
    if selected and "load" in cfg:
        src = torch.load(
            f"{cfg['load']}-{o['rank']}-{cfg['at']}.pt",
            map_location="cpu",
            weights_only=True,
        )
    if selected and "mask" in cfg:
        masks = torch.load(
            f"masks-{o['rank']}.pt", map_location="cpu", weights_only=True
        )
    for layer in o["layers"]:
        _pre, _post, pattern, flag, splits = bufs[o["tier"], layer]
        flag.fill_(False)
        o["split"] = splits
        if (
            selected
            and cfg.get("layer", layer) == layer
            and ("fill" in cfg or "load" in cfg)
        ):
            if "load" in cfg:
                pattern.copy_(src[cfg.get("field", "pre")][layer])
            else:
                pattern.fill_(cfg["fill"])
            if "mask" in cfg:
                flag.copy_(masks[cfg["mask"]][layer])
            else:
                flag.fill_(True)


def inspectbuf(cfg, o):
    if "start" not in o:
        return
    a, b = sum(o["lens"][:-1]), sum(o["lens"])
    pre, post, _pattern, flag, _ = zip(
        *(bufs[o["tier"], layer] for layer in o["layers"])
    )
    x, y = torch.stack(pre), torch.stack(post)
    o["unchanged"] = (x[:, a:b] == y[:, a:b]).flatten(2).sum(-1).tolist()
    o["width"] = x[0, 0].numel()
    if "fill" in cfg:
        o["matches"] = (y[:, :b] == cfg["fill"]).flatten(2).sum(-1).tolist()
    if cfg.get("save") and cfg.get("at") == o["prefix"][-1] and o["graph"]:
        torch.save(
            {
                "pre": x.cpu(),
                "post": y.cpu(),
                "meta": {
                    k: o[k]
                    for k in (
                        "prefix",
                        "lens",
                        "tier",
                        "ids",
                        "cu",
                        "sl",
                        "layers",
                        "m",
                    )
                },
            },
            f"{o['tag']}-{o['rank']}-{o['prefix'][-1]}.pt",
        )
    for f in flag:
        f.fill_(False)
