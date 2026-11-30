"""Loop skill through the shared subspace (no neurons): a gated edit whose trigger and payload both come from L
and reach S only through the closed-form map.

Same GSM8K setup, loop detector, labels and test slice as loop_diagnostic.py / lp_port.py.
At S layer a (about 60% depth), on S's residual stream h:
    h <- h - g(h) * c|d_S| * unit(u),   g(h) = sigmoid((t.h - theta) / tau)
  trigger t, threshold theta: Fisher LDA direction (closed form, (Sigma + lam I)^-1 (mu_loop - mu_prod)) separating
             looping from productive tokens; theta = the 95th percentile of t.h on productive training tokens of S
             (the gate fires on about 5% of productive tokens); tau = 0.1 sd of t.h on productive tokens.
  payload u: a loop direction (mean loop state - mean productive state).
Conditions (all at the same strength c, chosen on the tune slice with S's own gate, as lp_port.py SWEEP=1):
  S_native            t, u from S's own states                       (subspace programming inside S)
  ported              t = W_S->L t_L (L's trigger read through the map), u = Map(d_L)   (all from L)
  ported_trigger_S_payload / S_trigger_ported_payload            (which half carries the effect)
  always_on_ported    u = Map(d_L) added at every token, no gate   (constant steering, as loop_controls.py)
  null_random_trigger x N_RAND   random unit t in S space (theta, tau set the same way), payload Map(d_L)
  null_shuffled_L x N_SHUF       L's LDA on labels shuffled across texts, read through the map, payload Map(d_L)
Reported on 200 held-out problems: loop rate, accuracy, early coherence (NLL under L of the first 48 tokens),
the gate's held-out AUC and firing rates, and where `ported` falls in the null distribution. No training.

Run:  SL_S=HuggingFaceTB/SmolLM2-135M SL_L=Qwen/Qwen2.5-1.5B-Instruct SL_LAYER=18 SL_TAG=_135m_q1.5b \
      caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/subspace_loop.py
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from weightmap import WeightMap, align
from weightmap.models import empty_cache, hidden_states, hook_layer_output, model_device

HERE = Path(__file__).parent
S_NAME = os.environ.get("SL_S", "HuggingFaceTB/SmolLM2-135M")
L_NAME = os.environ.get("SL_L", "Qwen/Qwen2.5-1.5B-Instruct")
S_LAYER = int(os.environ.get("SL_LAYER", 18))
TAG = os.environ.get("SL_TAG", "")
OUT = HERE.parent / "results" / f"subspace_loop{TAG}.json"
MAX_NEW, W, N_DIR, N_TUNE = 256, 16, 400, 60
N_TEST = int(os.environ.get("SL_NTEST", 200))           # 1259 = every GSM8K test problem outside the tune slice
SCALES, LDA_LAM, FPR = [2.0, 4.0, 8.0], 1e-2, 0.05
N_RAND, N_SHUF = int(os.environ.get("SL_NRAND", 10)), int(os.environ.get("SL_NSHUF", 5))
SKIP_MIX = os.environ.get("SL_SKIP_MIX") == "1"            # drop the two half-swap conditions
torch.manual_seed(0)
rng = np.random.default_rng(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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


train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(N_DIR))
test_all = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0)
tune, test = test_all.select(range(N_TUNE)), test_all.select(range(N_TUNE, N_TUNE + N_TEST))
wm = WeightMap(large=L_NAME, small=S_NAME)
S, L, tokS, tokL = wm.small, wm.large, wm.tok_small, wm.tok_large
devS, devL = model_device(S), model_device(L)
GATE = {"fn": None}


def gate_hook(h):
    return h if GATE["fn"] is None else GATE["fn"](h)


def run(ds):
    ps = [prompt(r["question"]) for r in ds]
    with hook_layer_output(S, S_LAYER, gate_hook):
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


def summarize(name, ps, outs, loops, acc):
    r = {"loop_rate": round(sum(loops) / len(loops), 4), "accuracy": round(sum(acc) / len(acc), 4),
         "early_nll": round(early_nll(ps, outs), 4)}
    log(name, r)
    return r


# ------------------------------------------------ 1. labels, map, residual states at aligned tokens
ps, outs, _, _ = run(train)
items = []
for p, o in zip(ps, outs):
    ids = tokS(o, add_special_tokens=False).input_ids
    st = loop_start(ids)
    items.append((p + o, len(p) + (len(tokS.decode(ids[:st], skip_special_tokens=True)) if st is not None else 0),
                  st is not None))
log("loop texts", sum(x[2] for x in items), "productive", sum(not x[2] for x in items))
wm.fit([t for t, _, _ in items], layers=[S_LAYER], positions_per_text=32, batch_size=4, max_length=512,
       cka_texts=100, max_tokens=12000)
L_LAYER = wm.layer_match[S_LAYER]
log("map", wm.report())


@torch.no_grad()
def collect(per_text_loop=12, per_text_prod=4):
    """residual states of S and L at aligned tokens after each text's region start; label and text id"""
    HS, HL, Y, G = [], [], [], []
    for i in range(0, len(items), 4):
        chunk = items[i:i + 4]
        txt = [t for t, _, _ in chunk]
        enc_s, off_s = align.tokenize(tokS, txt, 512)
        enc_l, off_l = align.tokenize(tokL, txt, 512)
        hs = hidden_states(S, {k: v.to(devS) for k, v in enc_s.items()})[S_LAYER]
        hl = hidden_states(L, {k: v.to(devL) for k, v in enc_l.items()})[L_LAYER]
        for j, (_, c0, is_loop) in enumerate(chunk):
            pairs = [(a, b) for a, b in align.boundary_pairs(off_s[j], enc_s["attention_mask"][j].bool(),
                                                             off_l[j], enc_l["attention_mask"][j].bool())
                     if int(off_s[j][a, 1]) > c0]
            if not pairs:
                continue
            sel = rng.choice(len(pairs), min(per_text_loop if is_loop else per_text_prod, len(pairs)), replace=False)
            HS.append(hs[j, torch.tensor([pairs[k][0] for k in sel], device=devS)].float().cpu())
            HL.append(hl[j, torch.tensor([pairs[k][1] for k in sel], device=devL)].float().cpu())
            Y += [is_loop] * len(sel); G += [i + j] * len(sel)
        del hs, hl
        empty_cache(devS)
    return torch.cat(HS), torch.cat(HL), torch.tensor(Y), torch.tensor(G)


XS, XL, Y, G = collect()
norm_cap = 5 * float(XS.norm(dim=1).median())
keep = (XS.norm(dim=1) < norm_cap) & (XL.norm(dim=1) < 5 * float(XL.norm(dim=1).median()))
XS, XL, Y, G = XS[keep], XL[keep], Y[keep], G[keep]
ug = G.unique()
te_texts = set(ug[torch.randperm(len(ug), generator=torch.Generator().manual_seed(0))[:len(ug) // 5]].tolist())
te = torch.tensor([int(g) in te_texts for g in G])
tr = ~te
log("tokens: train", int(tr.sum()), "(loop", int((Y & tr).sum()), ") held-out", int(te.sum()))


def lda(X, y):
    X, y = X.double(), y.bool()
    mu1, mu0 = X[y].mean(0), X[~y].mean(0)
    Xc = torch.cat([X[y] - mu1, X[~y] - mu0])
    Sig = Xc.T @ Xc / len(Xc)
    t = torch.linalg.solve(Sig + LDA_LAM * float(Sig.diagonal().mean()) * torch.eye(len(Sig), dtype=Sig.dtype),
                           mu1 - mu0)
    return (t / t.norm()).float()


def auc(score, y):
    y = y.bool()
    r = score.argsort().argsort().double() + 1
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


W_s2l = wm._map(S_LAYER).small_to_large.W.float()          # [dS, dL]: S state -> L space (linear part)
dS = XS[tr][Y[tr]].mean(0) - XS[tr][~Y[tr]].mean(0)
dL = XL[tr][Y[tr]].mean(0) - XL[tr][~Y[tr]].mean(0)
dLS = wm.transport(dL, S_LAYER)
t_S = lda(XS[tr], Y[tr])
t_port = W_s2l @ lda(XL[tr], Y[tr])                          # L's trigger read on S's state through the map


def make_gate(t, u, scale):
    """theta and tau from S's productive training tokens; returns (hook fn, stats)"""
    t = t.float()
    sp = XS[tr][~Y[tr]] @ t
    theta, tau = float(sp.quantile(1 - FPR)), 0.1 * float(sp.std())
    vec = (u / u.norm() * scale * dS.norm()).to(devS)
    tt = t.to(devS)

    def fn(h):
        hf = h.float()
        g = torch.sigmoid((hf @ tt - theta) / tau)
        g = torch.where(hf.norm(dim=-1) < norm_cap, g, torch.zeros_like(g))
        return (hf - g[..., None] * vec).to(h.dtype)
    s_te = XS[te] @ t
    g_te = torch.sigmoid((s_te - theta) / tau)
    stats = {"auc_heldout": round(auc(s_te, Y[te]), 4),
             "fires_on_loop_heldout": round(float(g_te[Y[te]].mean()), 4),
             "fires_on_productive_heldout": round(float(g_te[~Y[te]].mean()), 4)}
    return fn, stats


def always_on(u, scale):
    vec = (u / u.norm() * scale * dS.norm()).to(devS)
    return lambda h: (h.float() - vec).to(h.dtype)


res = {"setup": {"S": S_NAME, "L": L_NAME, "S_layer": S_LAYER, "L_layer": L_LAYER, "fpr": FPR, "lda_lam": LDA_LAM,
                 "n_rand": N_RAND, "n_shuf": N_SHUF, "early_nll_judge": L_NAME},
       "map": wm.report(), "cos_dS_MapdL": round(float(torch.nn.functional.cosine_similarity(dS, dLS, dim=0)), 4),
       "cos_tS_tport": round(float(torch.nn.functional.cosine_similarity(t_S, t_port, dim=0)), 4)}
log("cos(d_S, Map d_L)", res["cos_dS_MapdL"], "cos(t_S, t_port)", res["cos_tS_tport"])

# ------------------------------------------------ 2. strength on the tune slice with S's own gate
GATE["fn"] = None
res["tune"] = {"base": summarize("TUNE base", *run(tune))}
cands = []
for sc in SCALES:
    GATE["fn"] = make_gate(t_S, dS, sc)[0]
    r = summarize(f"TUNE S_native x{sc}", *run(tune))
    res["tune"][f"S_native x{sc}"] = r
    if r["early_nll"] <= res["tune"]["base"]["early_nll"] * 1.15:
        cands.append((r["loop_rate"], -r["accuracy"], sc))
SC = min(cands)[2] if cands else SCALES[0]
res["setup"]["chosen_scale"] = SC
log("chosen strength", SC)

# ------------------------------------------------ 3. test
conds = {"S_native": (t_S, dS), "ported": (t_port, dLS)}
if not SKIP_MIX:
    conds.update({"ported_trigger_S_payload": (t_port, dS), "S_trigger_ported_payload": (t_S, dLS)})
for k in range(N_RAND):
    conds[f"null_random_trigger_{k}"] = (torch.randn(len(t_S), generator=torch.Generator().manual_seed(100 + k)), dLS)
for k in range(N_SHUF):
    perm = {int(g): bool(v) for g, v in zip(ug.tolist(), torch.rand(len(ug), generator=torch.Generator().manual_seed(200 + k)) < float(Y.float().mean()))}
    ysh = torch.tensor([perm[int(g)] for g in G[tr]])
    conds[f"null_shuffled_L_{k}"] = (W_s2l @ lda(XL[tr], ysh), dLS)
GATE["fn"] = None
res["test"] = {"base": summarize("TEST base", *run(test))}
GATE["fn"] = always_on(dLS, SC)
res["test"]["always_on_ported"] = summarize("TEST always_on_ported", *run(test))
for name, (t, u) in conds.items():
    fn, st = make_gate(t, u, SC)
    GATE["fn"] = fn
    res["test"][name] = {**summarize(f"TEST {name}", *run(test)), **st}
    OUT.write_text(json.dumps(res, indent=1, default=float))
GATE["fn"] = None
nulls = [v for k, v in res["test"].items() if k.startswith("null_")]
p = res["test"]["ported"]
res["ported_vs_null"] = {
    "null_loop_rates": sorted(v["loop_rate"] for v in nulls),
    "share_of_nulls_with_loop_rate_le_ported": round(sum(v["loop_rate"] <= p["loop_rate"] for v in nulls) / len(nulls), 3),
    "share_of_nulls_better_on_both (loops and coherence)": round(
        sum(v["loop_rate"] <= p["loop_rate"] and v["early_nll"] <= p["early_nll"] for v in nulls) / len(nulls), 3)}
OUT.write_text(json.dumps(res, indent=1, default=float))
log("ported vs null", json.dumps(res["ported_vs_null"]))
log("wrote", OUT)
