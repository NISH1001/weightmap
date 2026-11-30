"""H4 at the task level for facts: NQ-Open with Qwen2.5-3B as L (the MATH version is q3b_quick.py).
Same design as q3b_quick.py, with the NQ slices of s4_steer.py (tune 100, test 300) so base and S-native
reuse the 1.5B run's cache; transplant is tuned on the tune slice over S_LAYERS x {0.5, 1.0}.

Original notes (MATH version): Run after s3_map.py with WM_L/WM_OUT set to 3B.

1. 3B answers the 150 MATH-500 test problems (greedy, 512 tokens, same prompts as stage 1).
2. Who solves what on those 150: S = 0.5B, 1.5B (results/), 3B.
3. Steering, as in s4_steer.py but MATH only and without the stage-2 pass@8 groups:
   L->S (3B direction mapped into S) tuned on the same 40-problem tune slice over S_LAYERS x CS,
   S-native and random at the configurations selected in the 1.5B run, transplant at L14 beta 0.5
   (needs 3B at runtime). Reported on the same 110-problem test slice.
The correct-vs-wrong texts are the 1.5B run's (prompt + 1.5B's correct answer vs prompt + S's wrong answer),
encoded by 3B: s3 was run with the 1.5B train generations as gen_L_*_train.json. So the S-side direction,
base and S-native runs are identical to the 1.5B run and are reused from its cache.

Run:  WM_L=Qwen/Qwen2.5-3B-Instruct WM_OUT=exp1_3b caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python q3b_quick.py
"""
import numpy as np
from common import *

TASK = "nq"
CS = [1, 2, 4]
data = split_data(TASK, "test")

# ---------------------------------------------------------------- 1. 3B answers
f = f"gen_L_{TASK}_test.json"
if not (OUT / f).exists():
    tokL, L = load(L_NAME)
    t0 = time.time()
    outs = generate(tokL, L, [prompt_text(tokL, TASK, d["q"]) for d in data], max_new=max_new(TASK), bs=32)
    save(f, [{"id": d["id"], "out": o[0], "ok": correct(TASK, o[0], d["gold"])} for d, o in zip(data, outs)])
    log(f"3B generated {len(data)} in {time.time() - t0:.0f}s")
    del L
    torch.mps.empty_cache()

# ---------------------------------------------------------------- 2. who solves what
S1 = {r["id"]: bool(r["ok"]) for r in read(f"gen_S_{TASK}_test.json")}
M1 = {r["id"]: bool(r["ok"]) for r in json.loads((ROOT.parents[1] / "results" / "exp1" / f"gen_L_{TASK}_test.json").read_text())}
L1 = {r["id"]: bool(r["ok"]) for r in read(f)}
ids = [d["id"] for d in data]
venn = {}
for i in ids:
    k = "".join(n for n, s in (("S", S1), ("M", M1), ("L", L1)) if s[i]) or "none"
    venn[k] = venn.get(k, 0) + 1
overlap = {"acc": {"0.5B": np.mean([S1[i] for i in ids]), "1.5B": np.mean([M1[i] for i in ids]),
                   "3B": np.mean([L1[i] for i in ids])},
           "regions (S=0.5B, M=1.5B, L=3B)": dict(sorted(venn.items())),
           "S solved, also solved by 1.5B": f"{sum(S1[i] and M1[i] for i in ids)}/{sum(S1.values())}",
           "S solved, also solved by 3B": f"{sum(S1[i] and L1[i] for i in ids)}/{sum(S1.values())}",
           "1.5B solved, also solved by 3B": f"{sum(M1[i] and L1[i] for i in ids)}/{sum(M1.values())}",
           "target 3B-only vs S (3B ok, S wrong)": sum(L1[i] and not S1[i] for i in ids)}
overlap["acc"] = {k: round(float(v), 3) for k, v in overlap["acc"].items()}
log(json.dumps(overlap, indent=1))

# ---------------------------------------------------------------- 3. steering
tokS, S = load(S_NAME)
tokL, L = load(L_NAME)
dirs = torch.load(OUT / "dirs.pt", weights_only=False)
maps = torch.load(OUT / "maps.pt", weights_only=False)
match = {int(k): v for k, v in read("layer_match.json").items()}
log("layer match", match)


def unit(v):
    v = v.float()
    return v / v.norm()


def vec_for(method, a, c):
    d = dirs[TASK][a]
    if method == "random":
        v = torch.randn(d["S"].shape, generator=torch.Generator().manual_seed(1234 + a))
    else:
        v = d["S" if method == "S-native" else "LtoS"]
    return (unit(v) * c * d["S"].float().norm()).to(DEV)


def transplant_ctx(a, beta):
    W, b = maps[a]
    W, b = W.float().to(DEV), b.float().to(DEV)
    lL = match[a]

    def make(enc):
        hL = hidden_states(L, enc)[lL].float()
        target = hL @ W + b
        plen = enc.input_ids.shape[1]

        def fn(h):
            if h.shape[1] != plen:
                return h
            n = h.float().norm(dim=-1, keepdim=True)
            sink = n > 5 * n.median()
            return torch.where(sink, h.float(), (1 - beta) * h.float() + beta * target).to(h.dtype)
        return hook_layer(S, a, fn)
    return make


def run(items, cond):
    """same cache key as s4_steer.py; L-dependent conditions are tagged '3B' so they never hit 1.5B entries"""
    tag = "|3B" if cond[0] in ("L->S", "transplant") else ""
    key = f"{TASK}|{'|'.join(map(str, cond))}|{len(items)}|{items[0]['id']}{tag}"
    cache_f = OUT / "s4_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    if key in cache:
        return cache[key]
    ps = [prompt_text(tokS, TASK, d["q"]) for d in items]
    if cond[0] == "base":
        outs = generate(tokS, S, ps, max_new=max_new(TASK), bs=32)
    elif cond[0] == "transplant":
        outs = generate(tokS, S, ps, max_new=max_new(TASK), bs=16, prefill_fn=transplant_ctx(cond[1], cond[2]))
    else:
        with add_vec(S, cond[1], vec_for(*cond)):
            outs = generate(tokS, S, ps, max_new=max_new(TASK), bs=32)
    oks = [int(correct(TASK, o[0], d["gold"])) for d, o in zip(items, outs)]
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    cache[key] = oks
    cache_f.write_text(json.dumps(cache))
    log(f"  {key}: acc={np.mean(oks):.3f}")
    return oks


def boot_ci(x, y, n=5000):
    d = np.array(y) - np.array(x)
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


order = random.Random(7).sample(data, len(data))
tune, test = order[:100], order[100:]
scores = {g: float(np.mean(run(tune, g))) for g in [("L->S", a, c) for a in S_LAYERS for c in CS]}
best_LS = max(scores, key=scores.get)
tp = {g: float(np.mean(run(tune, g))) for g in [("transplant", a, b) for a in S_LAYERS for b in (0.5, 1.0)]}
best_tp = max(tp, key=tp.get)
scores.update(tp)
cfg = {"S-native": ("S-native", 10, 1), "L->S": best_LS, "random": ("random", best_LS[1], best_LS[2]),
       "transplant": best_tp}
log("L->S tune", scores, "best", best_LS)
res = {"base": run(test, ("base",))}
for m, c in cfg.items():
    res[m] = run(test, c)
res["3B (upper bound)"] = [int(L1[d["id"]]) for d in test]
groups = {"all": list(range(len(test))),
          "3B ok, S wrong (target)": [i for i, d in enumerate(test) if L1[d["id"]] and not S1[d["id"]]],
          "S already correct (damage check)": [i for i, d in enumerate(test) if S1[d["id"]]]}
table = {g: {"n": len(ix), **{m: round(float(np.mean([o[i] for i in ix])), 3) for m, o in res.items()}}
         for g, ix in groups.items() if ix}
report = {"overlap": overlap, "layer_match": match, "L->S_tune": {str(k): v for k, v in scores.items()},
          "configs": {k: list(v) for k, v in cfg.items()}, "table": table,
          "delta_vs_base_all (mean, 95% CI)": {m: boot_ci(res["base"], res[m]) for m in res if m != "base"}}
save("q3b_nq_report.json", report)
log(json.dumps(report, indent=1))
