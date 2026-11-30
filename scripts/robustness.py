"""Robustness of the Qwen ladder maps (3B, 1.5B, 0.5B). Same texts, positions and layers as qwen_ladder.py.

(a) Split seeds: held-out R² over 5 text-level splits, for trained L, L's embedding only, random-init L.
    "part L computes" = trained - embedding, reported as mean and sd over seeds.
(b) Out of domain: maps fitted on the in-domain texts (MATH + NQ generations) are tested on 300 arXiv
    abstracts (another domain, human-written). Compared with in-domain test R² and with a map fitted on
    other arXiv abstracts (the in-domain ceiling for that text).
(c) Chain controls for 3B -> 1.5B -> 0.5B: the trained chain vs the same chain with the middle model replaced by
    1.5B's embedding (a token-identity bottleneck) or by random-init 1.5B. If the chain only passed token
    identity, the embedding bottleneck would keep as much as the trained middle.
Layers (hidden-state indices): 0.5B S layers 9 and 14 -> idx 10, 15; 3B best -> 16, 26; 1.5B middle -> 10, 18;
3B source for the 1.5B middle -> 14, 26 (from qwen_ladder_results.json). No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/robustness.py
"""
import gc
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from weightmap import align, linalg
from weightmap.models import base_model, default_device, empty_cache

HERE = Path(__file__).parent
EXP1 = HERE.parent / "results" / "exp1"
OUT = HERE.parent / "results" / "robustness_results.json"
NAMES = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
         "3B": "Qwen/Qwen2.5-3B-Instruct"}
IDX = {"0.5B": [0, 10, 15], "1.5B": [0, 10, 18], "3B": [0, 14, 16, 26]}
RIDX = {"1.5B": [10, 18], "3B": [16, 26]}
# (S idx, 3B best idx, 1.5B middle idx, 3B source idx for the middle)
ROWS = [(10, 16, 10, 14), (15, 26, 18, 26)]
GRID = (1e-3, 1e-2, 1e-1, 1.0)
K, BS, MAXLEN, CAP, N_OOD = 32, 4, 512, 12000, 300
DEV = default_device()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]
ab = load_dataset("gfissore/arxiv-abstracts-2021", split="train")
pick = random.Random(0).sample(range(len(ab)), 4 * N_OOD)
ood = [ab[i]["abstract"].strip() for i in pick]
ood = [t for t in ood if len(t) > 200][:2 * N_OOD]   # first half: fit an OOD ceiling map; second half: OOD test
n_in = len(texts)
alltexts = texts + ood
tok = AutoTokenizer.from_pretrained(NAMES["0.5B"])
batches, groups = [], []
for i in range(0, len(alltexts), BS):
    chunk = alltexts[i:i + BS]
    enc, off = align.tokenize(tok, chunk, MAXLEN)
    pos = []
    for j in range(len(chunk)):
        m = enc["attention_mask"][j].bool()
        pairs = align.boundary_pairs(off[j], m, off[j], m)
        if len(pairs) > K:
            g = torch.Generator().manual_seed(i + j)
            pairs = [pairs[t] for t in torch.randperm(len(pairs), generator=g)[:K].sort().values.tolist()]
        pos.append(torch.tensor([p[0] for p in pairs]))
        groups.append(torch.full((len(pairs),), i + j))
    batches.append((enc, pos))
groups = torch.cat(groups)
n_layers = {k: AutoConfig.from_pretrained(v).num_hidden_layers for k, v in NAMES.items()}


@torch.no_grad()
def collect(key, idx, random_init=False):
    name = NAMES[key]
    if random_init:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model = model.to(DEV).eval()
    idx = sorted(set(idx) | ({n_layers[key] // 2} if not random_init else set()))
    store = {i: [] for i in idx}
    for enc, pos in batches:
        hs = base_model(model)(**{k: v.to(DEV) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        for j, p in enumerate(pos):
            for i in store:
                store[i].append(hs[i][j, p.to(DEV)].half().cpu())
        del hs
        empty_cache(torch.device(DEV))
    del model
    gc.collect(); empty_cache(torch.device(DEV))
    log("collected", key, "(random)" if random_init else "")
    return {i: torch.cat(v) for i, v in store.items()}


H = {k: collect(k, IDX[k]) for k in NAMES}
R = {k: collect(k, RIDX[k], random_init=True) for k in RIDX}
keep = torch.ones(len(groups), dtype=torch.bool)
for k in NAMES:
    nm = H[k][n_layers[k] // 2].float().norm(dim=1)
    keep &= nm < 5 * nm.median()
for D in (*H.values(), *R.values()):
    for i in D:
        D[i] = D[i][keep]
groups = groups[keep]
is_in = groups < n_in
in_rows = is_in.nonzero().squeeze(-1)
in_rows = in_rows[torch.randperm(len(in_rows), generator=torch.Generator().manual_seed(0))][:CAP]
ood_fit = ((groups >= n_in) & (groups < n_in + N_OOD)).nonzero().squeeze(-1)
ood_test = (groups >= n_in + N_OOD).nonzero().squeeze(-1)
log("rows: in-domain", len(in_rows), "ood fit", len(ood_fit), "ood test", len(ood_test))


def splits(rows, seed):
    tr, te = linalg.split(len(rows), 0.2, seed, groups[rows])
    tr_in, va_in = (tr[t] for t in linalg.split(len(tr), 0.2, seed + 100, groups[rows][tr]))
    return rows[tr], rows[te], rows[tr_in], rows[va_in]


def fit(X, Y, tr, tr_in, va_in):
    X, Y = X.float(), Y.float()
    lam = max(GRID, key=lambda l_: linalg.r2(linalg.fit_ridge(X[tr_in], Y[tr_in], l_), X[va_in], Y[va_in]))
    return linalg.fit_ridge(X[tr], Y[tr], lam)


def r2(f, X, Y):
    return round(float(linalg.r2(f, X.float(), Y.float())), 4)


res = {"setup": {"models": NAMES, "rows": ROWS, "n_ood_texts": len(ood)}, "seeds": [], "ood": [], "chain": []}
S = H["0.5B"]
# (a) split seeds
for s_idx, l3, m, l3m in ROWS:
    Y = S[s_idx]
    pairs = {"3B->0.5B": (H["3B"][l3], H["3B"][0], R["3B"][l3]), "1.5B->0.5B": (H["1.5B"][m], H["1.5B"][0], R["1.5B"][m])}
    for name, (Xt, Xe, Xr) in pairs.items():
        vals = {"trained": [], "embedding": [], "random_init": [], "part_L_computes": []}
        for seed in range(5):
            tr, te, tr_in, va_in = splits(in_rows, seed)
            t = r2(fit(Xt, Y, tr, tr_in, va_in), Xt[te], Y[te])
            e = r2(fit(Xe, Y, tr, tr_in, va_in), Xe[te], Y[te])
            rr = r2(fit(Xr, Y, tr, tr_in, va_in), Xr[te], Y[te])
            for k_, v in (("trained", t), ("embedding", e), ("random_init", rr), ("part_L_computes", t - e)):
                vals[k_].append(round(v, 4))
        row = {"pair": name, "S_idx": s_idx, **{k_: {"mean": round(sum(v) / 5, 4),
                                                       "sd": round(float(torch.tensor(v).std()), 4), "all": v}
                                                for k_, v in vals.items()}}
        res["seeds"].append(row)
        log("seeds", json.dumps({k_: row[k_] if not isinstance(row[k_], dict) else row[k_]["mean"] for k_ in row}))
OUT.write_text(json.dumps(res, indent=1))

# (b) out of domain
tr, te, tr_in, va_in = splits(in_rows, 0)
otr, ote, otr_in, ova_in = splits(ood_fit, 0)
for s_idx, l3, m, _ in ROWS:
    Y = S[s_idx]
    for name, Xt, Xe in (("3B->0.5B", H["3B"][l3], H["3B"][0]), ("1.5B->0.5B", H["1.5B"][m], H["1.5B"][0])):
        row = {"pair": name, "S_idx": s_idx}
        for tag, X in (("trained", Xt), ("embedding", Xe)):
            f_in = fit(X, Y, tr, tr_in, va_in)
            f_ood = fit(X, Y, otr, otr_in, ova_in)
            row[tag] = {"in_domain_test": r2(f_in, X[te], Y[te]), "ood_test_in_domain_map": r2(f_in, X[ood_test], Y[ood_test]),
                        "ood_test_ood_map": r2(f_ood, X[ood_test], Y[ood_test])}
        row["part_L_computes_ood"] = round(row["trained"]["ood_test_in_domain_map"] - row["embedding"]["ood_test_in_domain_map"], 4)
        res["ood"].append(row)
        log("ood", json.dumps(row))
OUT.write_text(json.dumps(res, indent=1))

# (c) chain controls
for s_idx, l3, m, l3m in ROWS:
    Y = S[s_idx]
    X3 = H["3B"][l3m]
    row = {"S_idx": s_idx, "src_3B_idx": l3m, "mid_1.5B_idx": m,
           "direct_3B_to_0.5B": r2(fit(H["3B"][l3], Y, tr, tr_in, va_in), H["3B"][l3][te], Y[te])}
    for tag, M in (("trained_mid", H["1.5B"][m]), ("embedding_mid", H["1.5B"][0]), ("random_init_mid", R["1.5B"][m])):
        f1 = fit(X3, M, tr, tr_in, va_in)
        f2 = fit(M, Y, tr, tr_in, va_in)
        P = f2(f1(X3[te].float()).float())
        Yt = Y[te].float()
        row[tag] = {"stage1": r2(f1, X3[te], M[te]),
                    "chained": round(float(1 - ((Yt - P) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum()), 4)}
        row[tag]["kept_vs_direct"] = round(row[tag]["chained"] / row["direct_3B_to_0.5B"], 3)
    res["chain"].append(row)
    log("chain", json.dumps(row))
OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
