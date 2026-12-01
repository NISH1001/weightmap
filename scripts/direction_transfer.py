"""Does the DIRECTION of a weight edit carry from L to S through the map?

The loop edit on S's down_proj is rank-1: dW = strength * u v^T. v = trigger (when to push), u = payload (which
way to push). Here the trigger is the same in every condition: S's own 8-neuron trigger (Barry-style LP on S's
MLP neurons with S's labels). Only the payload direction u changes:

  A  own          u = d_S, S's own loop direction (ceiling)
  B  mapped       u = Map(d_L): L's loop direction carried by a map fitted on UNRELATED text (exp1 MATH/NQ answers)
  C  relabelled   u = Map(d_L') where d_L' uses loop/productive labels shuffled over texts, same map (null)
  D  random       u = random direction (null)
All u are scaled to the same norm (strength * |d_S|), so only the direction differs.

Layer and strength are chosen per condition on a tuning slice (200 GSM8K train problems that are not used for
the directions): lowest loop rate with early NLL within +15% of base. Every condition, nulls included, gets its
own best layer and strength. Then one run per condition on the test slice (1,259 GSM8K test problems).

Rule fixed before the run: B passes if its test loop rate is below base, below C and below D, with early NLL
within +15% of base. Per-problem loop flags are saved for paired statistics.
No training: forward passes, closed-form ridge, linear programs.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/direction_transfer.py
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

from weightmap import WeightMap, align
from weightmap.models import empty_cache, model_device

HERE = Path(__file__).parent
EXP1 = HERE.parent / "results" / "exp1"
S_NAME = os.environ.get("DT_S", "HuggingFaceTB/SmolLM2-135M")
L_NAME = os.environ.get("DT_L", "Qwen/Qwen2.5-1.5B-Instruct")
TAG = os.environ.get("DT_TAG", "")
LAYERS = [int(x) for x in os.environ.get("DT_LAYERS", "12,15,18,21").split(",")]
SCALES = [float(x) for x in os.environ.get("DT_SCALES", "2,4").split(",")]
N_TEST = int(os.environ.get("DT_NTEST", 1259))
N_TUNE = int(os.environ.get("DT_NTUNE", 200))
OUT = HERE.parent / "results" / f"direction_transfer{TAG}.json"
MAX_NEW, W, N_DIR, N_COLS, EPS, LAM, N_TOK, PREFILTER = 256, 16, 400, 8, 0.1, 1.0, 400, 1000
torch.manual_seed(0)
rng = np.random.default_rng(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------ GSM8K + loop detector (identical to lp_port.py)
def prompt(q):
    return f"Question: {q}\nAnswer: Let's think step by step."


def gold(a):
    return a.split("####")[-1].strip().replace(",", "")


def answer(t):
    m = re.findall(r"-?\d[\d,]*\.?\d*", t.split("\nQuestion:")[0])
    return m[-1].replace(",", "").rstrip(".") if m else ""


def loop_start(ids):
    seen, rep = set(), []
    for t in range(len(ids)):
        if t + 1 < W:
            rep.append(False); continue
        w = tuple(ids[t + 1 - W:t + 1]); rep.append(w in seen); seen.add(w)
    n, suf, start = len(rep), 0, None
    for t in range(n - 1, -1, -1):
        suf += rep[t]
        if n - t >= 64 and suf / (n - t) >= 0.8:
            start = t
    return start


tr_all = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0)
train, tune = tr_all.select(range(N_DIR)), tr_all.select(range(N_DIR, N_DIR + N_TUNE))
test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(60, 60 + N_TEST))
wm = WeightMap(large=L_NAME, small=S_NAME)
S, L, tokS, tokL = wm.small, wm.large, wm.tok_small, wm.tok_large
devS, devL = model_device(S), model_device(L)


def run(ds):
    ps = [prompt(r["question"]) for r in ds]
    outs = wm.generate(ps, max_new_tokens=MAX_NEW, batch_size=40)
    loops = [loop_start(tokS(o, add_special_tokens=False).input_ids) is not None for o in outs]
    acc = [answer(o) == gold(r["answer"]) for o, r in zip(outs, ds)]
    return ps, outs, loops, acc


@torch.no_grad()
def early_nll(ps, outs, n_tok=48):
    tot, cnt = 0.0, 0
    for p, o in zip(ps, outs):
        comp = tokL(o, add_special_tokens=False).input_ids[:n_tok]
        if not comp:
            continue
        pid = tokL(p).input_ids
        lp = torch.log_softmax(L(torch.tensor([pid + comp], device=devL)).logits.float()[0, len(pid) - 1:-1], -1)
        tot -= float(lp.gather(-1, torch.tensor(comp, device=devL).unsqueeze(-1)).sum()); cnt += len(comp)
    empty_cache(devL)
    return tot / max(cnt, 1)


def summarize(name, ps, outs, loops, acc, keep_flags=False):
    r = {"loop_rate": round(sum(loops) / len(loops), 4), "accuracy": round(sum(acc) / len(acc), 4),
         "early_nll": round(early_nll(ps, outs), 4)}
    log(name, r)
    if keep_flags:
        r["loops"] = [int(x) for x in loops]
    return r


# ------------------------------------------------ 1. S's own outputs -> loop / productive texts
ps, outs, loops, _ = run(train)
items = []                                       # (text, region_start_char, is_loop)
for p, o in zip(ps, outs):
    ids = tokS(o, add_special_tokens=False).input_ids
    st = loop_start(ids)
    if st is None:
        items.append((p + o, len(p), False))
    else:
        items.append((p + o, len(p) + len(tokS.decode(ids[:st], skip_special_tokens=True)), True))
is_loop = torch.tensor([x[2] for x in items])
log("loop texts", int(is_loop.sum()), "productive", int((~is_loop).sum()))

# ------------------------------------------------ 2. map fitted on unrelated text; directions per layer
other = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json") for r in json.loads((EXP1 / f).read_text())]
other = [t for t in other if len(t.strip()) > 20]
wm.fit(other, layers=LAYERS, positions_per_text=32, batch_size=4, max_length=512, cka_texts=100, max_tokens=12000)
log("map", json.dumps(wm.report()))
texts, starts = [t for t, _, _ in items], [c for _, c, _ in items]
perm = is_loop[torch.randperm(len(is_loop), generator=torch.Generator().manual_seed(0))]   # shuffled labels


def cos(a, b):
    return round(float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0)), 4)


DIRS, info = {}, {}
for l_ in LAYERS:
    ES = wm.encode(texts, l_, "small", starts)
    EL = wm.encode(texts, wm.layer_match[l_], "large", starts)
    assert len(ES) == len(items) == len(EL), "a text had no tokens after its region start"
    dS = ES[is_loop].mean(0) - ES[~is_loop].mean(0)
    dLS = wm.transport(EL[is_loop].mean(0) - EL[~is_loop].mean(0), l_)
    dNull = wm.transport(EL[perm].mean(0) - EL[~perm].mean(0), l_)
    dRand = torch.randn(dS.shape, generator=torch.Generator().manual_seed(l_))
    DIRS[l_] = {"A_own": dS, "B_mapped": dLS, "C_relabelled": dNull, "D_random": dRand}
    info[l_] = {"L_layer": wm.layer_match[l_], "dS_norm": round(float(dS.norm()), 3),
                "cos_with_own": {k: cos(dS, v) for k, v in DIRS[l_].items() if k != "A_own"}}
    log("layer", l_, json.dumps(info[l_]))
empty_cache(devS)


# ------------------------------------------------ 3. S's own trigger per layer (LP on S's MLP neurons)
@torch.no_grad()
def collect(per_loop=12, per_prod=4):
    H, G, Y = {l_: [] for l_ in LAYERS}, [], []
    for i in range(0, len(items), 4):
        chunk = items[i:i + 4]
        enc, off = align.tokenize(tokS, [t for t, _, _ in chunk], 512)
        store, hooks = {}, []
        for l_ in LAYERS:
            hooks.append(S.model.layers[l_].mlp.down_proj.register_forward_pre_hook(
                lambda m, a, l_=l_: store.__setitem__(l_, a[0])))
        try:
            S.model(**{k: v.to(devS) for k, v in enc.items()})
        finally:
            for h in hooks:
                h.remove()
        for j, (_, c0, lab) in enumerate(chunk):
            pos = align.positions_from_char(off[j], enc["attention_mask"][j].bool(), c0)
            if not pos:
                continue
            n = min(per_loop if lab else per_prod, len(pos))
            sel = torch.tensor([pos[k] for k in rng.choice(len(pos), n, replace=False)], device=devS)
            for l_ in LAYERS:
                H[l_].append(store[l_][j, sel].float().cpu())
            G += [i + j] * n; Y += [lab] * n
        del store
        empty_cache(devS)
    return {l_: torch.cat(v).numpy() for l_, v in H.items()}, np.array(G), np.array(Y)


HID, G, Y = collect()
u_txt = np.unique(G)
te_txt = set(np.random.default_rng(0).choice(u_txt, max(1, int(0.2 * len(u_txt))), replace=False).tolist())
is_te = np.array([g in te_txt for g in G])
log("trigger tokens: loop", int(Y.sum()), "productive", int((~Y).sum()), "held-out", int(is_te.sum()))


def solve_lp(A_le, b_le, n_var, n_slack, slack_rows):
    c = np.concatenate([np.ones(2 * n_var), LAM * np.ones(n_slack)])
    S_mat = csr_matrix((-np.ones(len(slack_rows)), (np.arange(len(slack_rows)), slack_rows)),
                       shape=(len(slack_rows), n_slack))
    A = hstack([csr_matrix(np.hstack([A_le, -A_le])), S_mat]).tocsr()
    r = linprog(c, A_ub=A, b_ub=b_le, bounds=(0, None), method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r.x[:n_var] - r.x[n_var:2 * n_var]


def loop_lp(HR, HP, cols):
    R, P = HR[:, cols], HP[:, cols]
    nR, nP = len(R), len(P)
    A = np.vstack([R, P, -P]); b = np.concatenate([-np.ones(nR), EPS * np.ones(2 * nP)])
    return solve_lp(A, b, len(cols), nR + nP, np.concatenate([np.arange(nR), nR + np.arange(nP), nR + np.arange(nP)]))


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return float((ranks[len(pos):].sum() - len(neg) * (len(neg) + 1) / 2) / (len(pos) * len(neg)))


def sub(X, n):
    return X[rng.choice(len(X), n, replace=False)] if len(X) > n else X


TRIG = {}
for l_ in LAYERS:
    X = HID[l_]
    Rtr, Ptr = X[Y & ~is_te], X[~Y & ~is_te]
    eff = np.abs(Rtr.mean(0) - Ptr.mean(0)) / (np.vstack([Rtr, Ptr]).std(0) + 1e-6)
    cols = np.argsort(-eff)[:PREFILTER]
    HR, HP = sub(Rtr, N_TOK), sub(Ptr, N_TOK)
    v = loop_lp(HR, HP, cols)
    keep = cols[np.argsort(-(np.abs(v) * np.vstack([HR, HP])[:, cols].std(0)))[:N_COLS]]
    v8 = loop_lp(HR, HP, keep)
    TRIG[l_] = (keep, v8)
    info[l_]["trigger_auc_heldout"] = round(auc(X[Y & is_te][:, keep] @ v8, X[~Y & is_te][:, keep] @ v8), 4)
    info[l_]["trigger_cols"] = keep.tolist()
    log("layer", l_, "S-own trigger AUC", info[l_]["trigger_auc_heldout"])
del HID

# ------------------------------------------------ 4. tune layer and strength per condition, then test once
W0 = {l_: S.model.layers[l_].mlp.down_proj.weight.data.clone() for l_ in LAYERS}


def apply_edit(l_, u, scale):
    cols, v = TRIG[l_]
    u = (u / u.norm()).float().to(devS)
    Wf = W0[l_].float().clone()
    Wf[:, torch.as_tensor(cols, device=devS)] += (scale * float(DIRS[l_]["A_own"].norm())) * u[:, None] \
        * torch.as_tensor(v, dtype=torch.float32, device=devS)[None]
    S.model.layers[l_].mlp.down_proj.weight.data = Wf.to(W0[l_].dtype)


def restore(l_):
    S.model.layers[l_].mlp.down_proj.weight.data = W0[l_].clone()


CONDS = ["A_own", "B_mapped", "C_relabelled", "D_random"]
res = {"setup": {"S": S_NAME, "L": L_NAME, "layers": LAYERS, "scales": SCALES, "n_tune": N_TUNE, "n_test": N_TEST,
                 "trigger": "S's own 8-neuron LP trigger in every condition", "map_texts": "exp1 MATH + NQ answers of L",
                 "early_nll_judge": L_NAME,
                 "rule": "B below base, C and D on test; early NLL within +15% of base"},
       "map": wm.report(), "layers": {str(k): v for k, v in info.items()}, "tune": {}, "chosen": {}, "test": {}}
res["tune"]["base"] = summarize("TUNE base", *run(tune))
OUT.write_text(json.dumps(res, indent=1))
for c_ in CONDS:
    for l_ in LAYERS:
        for sc in SCALES:
            apply_edit(l_, DIRS[l_][c_], sc)
            res["tune"][f"{c_}|L{l_}|x{sc}"] = summarize(f"TUNE {c_} L{l_} x{sc}", *run(tune))
            restore(l_)
    OUT.write_text(json.dumps(res, indent=1))
cap = res["tune"]["base"]["early_nll"] * 1.15
for c_ in CONDS:
    rows = [(r["loop_rate"], r["early_nll"], k) for k, r in res["tune"].items() if k.startswith(c_)]
    ok = [x for x in rows if x[1] <= cap]
    best = min(ok) if ok else min(rows, key=lambda x: x[1])
    _, l_s, sc_s = best[2].split("|")
    res["chosen"][c_] = {"layer": int(l_s[1:]), "scale": float(sc_s[1:]), "tune_loop_rate": best[0],
                         "tune_early_nll": best[1], "within_nll_cap": bool(ok)}
    log("chosen", c_, json.dumps(res["chosen"][c_]))
res["test"]["base"] = summarize("TEST base", *run(test), keep_flags=True)
OUT.write_text(json.dumps(res, indent=1))
for c_ in CONDS:
    l_, sc = res["chosen"][c_]["layer"], res["chosen"][c_]["scale"]
    apply_edit(l_, DIRS[l_][c_], sc)
    res["test"][c_] = summarize(f"TEST {c_} L{l_} x{sc}", *run(test), keep_flags=True)
    restore(l_)
    OUT.write_text(json.dumps(res, indent=1))

# paired bootstrap on per-problem loop flags
F = {k: np.array(v["loops"], dtype=float) for k, v in res["test"].items()}
bs = np.random.default_rng(0).integers(0, N_TEST, (5000, N_TEST))
res["paired_bootstrap"] = {}
for a, b in (("B_mapped", "base"), ("B_mapped", "C_relabelled"), ("B_mapped", "D_random"), ("A_own", "base"),
             ("B_mapped", "A_own")):
    d = (F[a] - F[b])[bs].mean(1)
    res["paired_bootstrap"][f"{a}-{b}"] = {"diff": round(float((F[a] - F[b]).mean()), 4),
                                           "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                                           "p_ge_0": round(float((d >= 0).mean()), 4)}
t_ = res["test"]
res["passes_rule"] = bool(t_["B_mapped"]["loop_rate"] < min(t_["base"]["loop_rate"], t_["C_relabelled"]["loop_rate"],
                                                             t_["D_random"]["loop_rate"])
                          and t_["B_mapped"]["early_nll"] <= t_["base"]["early_nll"] * 1.15)
OUT.write_text(json.dumps(res, indent=1))
log("bootstrap", json.dumps(res["paired_bootstrap"]))
log("passes rule:", res["passes_rule"], "wrote", OUT)
