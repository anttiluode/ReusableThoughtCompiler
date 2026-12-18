"""ReusableThoughtCompiler v2: find an operation in the model's own episodes, test it from outside, compile it into
the weights as a reversible patch, and check what else it touched.

    python compiler.py              the whole thing, one command; writes runs/<time>/
    python compiler.py --quick      fewer blocks and steps, to see that it runs
    python compiler.py --tiny       random tiny model, plumbing only

THE EPISODE. "Word: hot\nzorp:" means nothing to the model: zorp is a made-up word. Shown five examples first
("Word: big\nzorp: small" ...), it works out that zorp means the opposite and answers "cold". That in-context
journey changes the state at the answer position. Its change after block L:

    Delta(x) = state after the journey - state of the bare frame

THE OPERATION, FROM OUTSIDE. Added to the bare frame's state after block L, scored on whole word families never used
for fitting. Arms: none, random (as long as the mean Delta), mean (one fixed steering vector), nearest (the Delta
of the most similar training episode: memory-of-memories retrieval), learned (a low-rank map from the bare state to
Delta), oracle (the word's own Delta: the ceiling).

THREE SPLITS. Test families: never used for anything but the final score. Validation families (one family of each
relation's training side): choose each operation's block and when to stop refining. Fit families: everything else.

THE COMPILE (v2). Each operation gets its own block, chosen on validation. One patch per block, on W_up:
    1. detectors: reduced-rank ridge from the MLP input x to the wanted change, Delta on its cued bare frames and
       ZERO on the background (ordinary text at every position, the plain frame, the few-shot frames, and the other
       operations' cues). So wanted(x) = Q (V^T x).
    2. actuators: the MLP's output is W_down (g * W_up x), g = silu(W_gate x). W_up -> W_up + U V^T changes it by
       W_down diag(g) U (V^T x), exactly. Closed form: g at its mean, smallest U with W_down diag(g) U = Q.
    3. refined: U fitted to the exact per-state gates, checked on the validation families as it goes, and the best
       step kept (step 0, the closed form, included). v1 had no stopping and overfitted (capital answered Berlin).

CONTROLS. The same patches at the same sizes in random directions, and conventional low-rank fine-tuning (LoRA on
the same W_up, the same rank, trained by gradient descent through the model on the same cued frames with a KL
penalty on the same background, stopped on the same validation families).

WHAT ELSE IT TOUCHED. With every patch on at once: the cued answers, a full wrong-cue matrix, the few-shot frames,
the plain frame, KL and top-token agreement on text it never saw (hand-written and the model's own continuations),
ordinary-phrasing facts ("The capital of Japan is"), and exact restoration.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch

import data as Dt
import lm as L

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("none", "random", "mean", "nearest", "learned", "oracle")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------- linear algebra
def rrr(X, Y, Xq, rank, lam, intercept=True):
    """Reduced-rank ridge X -> Y (dual form). Returns (predictions for Xq, (B, Q, x mean, y mean))."""
    X, Y, Xq = (np.asarray(a, np.float64) for a in (X, Y, Xq))
    xm = X.mean(0) if intercept else np.zeros(X.shape[1])
    ym = Y.mean(0) if intercept else np.zeros(Y.shape[1])
    Xc, Yc = X - xm, Y - ym
    K = Xc @ Xc.T
    s = max(float(np.mean(np.diag(K))), 1e-12)
    A = np.linalg.solve(K + lam * s * np.eye(len(K)), Yc)
    B = Xc.T @ A
    _, _, Vt = np.linalg.svd(Xc @ B, full_matrices=False)
    Q = Vt[:min(rank, len(Vt))].T
    return (Xq - xm) @ B @ Q @ Q.T + ym, (B, Q, xm, ym)


def choose_lam(X, Y, rank, grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0), folds=3, seed=0):
    if len(X) < 2 * folds:
        return 1.0
    part = np.random.default_rng(seed).permutation(len(X)) % folds
    err = []
    for lam in grid:
        e = 0.0
        for f in range(folds):
            tr, va = part != f, part == f
            P, _ = rrr(X[tr], Y[tr], X[va], rank, lam)
            e += float(((P - Y[va]) ** 2).sum())
        err.append(e)
    return grid[int(np.argmin(err))]


def family_split(pairs, idx, rng, share, min_test=2):
    """Split the pairs at `idx` by family: whole families go to the second part until it holds `share` of them."""
    idx = np.asarray(idx)
    fams = sorted({pairs[i][2] for i in idx})
    if len(fams) < 2:
        p = rng.permutation(idx)
        k = max(int(round(share * len(idx))), min(min_test, len(idx) - 1))
        return np.sort(p[k:]), np.sort(p[:k])
    rng.shuffle(fams)
    held, cnt = [], 0
    for f in fams:
        if cnt >= share * len(idx) or len(held) >= len(fams) - 1:
            break
        held.append(f)
        cnt += sum(1 for i in idx if pairs[i][2] == f)
    a = np.array([i for i in idx if pairs[i][2] not in held])
    b = np.array([i for i in idx if pairs[i][2] in held])
    return a, b


def compile_block(lm, block, Xt, Yt, Xb, rank, protect=1.0, refine=300, val_fn=None, log=say):
    """One protected low-rank W_up patch at `block` that maps cued states Xt to the changes Yt and background states
    Xb to nothing. val_fn(dW) -> score decides how long to refine (None: closed form only).
    Returns dict(U, V, Q, U_closed, step, trace, ...)."""
    w = np.sqrt(protect * len(Xt) / max(len(Xb), 1))
    X = np.concatenate([Xt, w * Xb])
    Y = np.concatenate([Yt, np.zeros((len(Xb), Yt.shape[1]))])
    best = None
    for lam in (1e-2, 1e-1, 1.0):
        _, (B, Q, _, _) = rrr(X, Y, X[:1], rank, lam, intercept=False)
        want = Xt @ B @ Q
        fid = float(np.mean(np.sum(want @ Q.T * Yt, 1) / (np.linalg.norm(want, axis=1) * np.linalg.norm(Yt, axis=1) + 1e-9)))
        leak = float(np.linalg.norm(Xb @ B @ Q, axis=1).mean() / (np.linalg.norm(Yt, axis=1).mean() + 1e-9))
        if best is None or fid - leak > best[0]:
            best = (fid - leak, lam, B, Q, fid, leak)
    _, lam, B, Q, fid, leak = best
    V = B @ Q
    g = lm.gate(block, Xt).mean(0)
    Wd = lm.down(block)
    Ag = Wd * g[None]
    M = Ag @ Ag.T
    U = Ag.T @ np.linalg.solve(M + 1e-4 * np.trace(M) / lm.d * np.eye(lm.d), Q)
    out = dict(V=V.astype(np.float32), Q=Q.astype(np.float32), U_closed=U.astype(np.float32), ridge=lam,
               fit_cos=fid, background_leak=leak, rank=int(Q.shape[1]))
    if refine <= 0 or val_fn is None:
        out.update(U=out["U_closed"], step=0, trace=[], val=[])
        return out
    dev = lm.dev
    Xall = np.concatenate([Xt, Xb])
    T = torch.as_tensor(np.concatenate([Yt, np.zeros((len(Xb), lm.d))]), device=dev, dtype=torch.float32)
    Wt = torch.as_tensor(np.concatenate([np.ones(len(Xt)), np.full(len(Xb), w ** 2)]), device=dev, dtype=torch.float32)
    G = torch.as_tensor(lm.gate(block, Xall), device=dev)
    S = torch.as_tensor(Xall @ V, device=dev, dtype=torch.float32)
    Wdt = torch.as_tensor(Wd, device=dev)
    Up = torch.nn.Parameter(torch.as_tensor(U, device=dev, dtype=torch.float32).clone())
    norm = float((Wt * (T ** 2).sum(1)).sum())
    every = max(refine // 10, 1)
    with torch.enable_grad():
        opt = torch.optim.Adam([Up], lr=float(Up.detach().abs().mean()) * 0.05 + 1e-8)
        trace, vals, keep = [], [], None
        for step in range(refine + 1):
            if step % every == 0 or step == refine:
                Ucur = Up.detach().cpu().numpy()
                v = float(val_fn(Ucur @ V.T))
                vals.append((step, v))
                if keep is None or v > keep[0] + 1e-9:
                    keep = (v, step, Ucur.copy())
            if step == refine:
                break
            pred = (G * (S @ Up.T)) @ Wdt.T
            loss = (Wt * ((pred - T) ** 2).sum(1)).sum() / norm
            if step % every == 0:
                trace.append((step, float(loss)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    out.update(U=keep[2].astype(np.float32), step=keep[1], trace=trace, val=vals)
    log(f"  block {block}: closed-form validation {vals[0][1]:.2f}, best {keep[0]:.2f} at step {keep[1]} of {refine}; "
        f"exact-gate error {trace[0][1]:.3f} -> {trace[-1][1]:.3f}")
    return out


# ---------------------------------------------------------------------- the study
class Study:
    def __init__(self, lm, a, folder):
        self.lm, self.a, self.folder = lm, a, folder
        self.rng = np.random.default_rng(a.seed)
        self.rels = [r for r in a.relations if r in Dt.R]
        f = (0.39, 0.5, 0.57, 0.61, 0.64, 0.68, 0.71, 0.79, 0.86) if not a.quick else (0.5, 0.61, 0.71)
        self.sweep = sorted({min(max(int(round(lm.n * x)), 1), lm.n - 2) for x in f})
        self.res = dict(sweep=self.sweep, relations={})
        self.E = {}

    # ------------------------------------------------------------------ episodes
    def episodes(self):
        lm, a = self.lm, self.a
        for r in self.rels:
            pairs, cue = Dt.R[r], Dt.CUES[r]
            allidx = np.arange(len(pairs))
            trv, te = family_split(pairs, allidx, self.rng, a.test_share)
            tr, va = family_split(pairs, trv, self.rng, 0.25)
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            tgt = [lm.first(y) for y in ys]
            demos = []
            for i in range(len(pairs)):
                pool = [j for j in trv if j != i]
                demos.append([[(xs[j], ys[j]) for j in self.rng.choice(pool, size=min(a.shots, len(pool)), replace=False)]
                              for _ in range(a.demo_sets)])
            Z = [Dt.zero(x, cue) for x in xs]
            F = [Dt.few(xs[i], cue, d) for i in range(len(xs)) for d in demos[i]]
            P = [Dt.plain(x) for x in xs]
            base_f = lm.answer(F, [tgt[i] for i in range(len(xs)) for _ in range(a.demo_sets)])
            fhit = base_f["hit"].reshape(len(xs), a.demo_sets).mean(1)
            solved = fhit >= 2 / 3
            Sz, Sf, Sp = lm.states(Z, self.sweep), lm.states(F, self.sweep), lm.states(P, self.sweep)
            delta = {l: Sf[l]["out"].reshape(len(xs), a.demo_sets, -1).mean(1) - Sz[l]["out"] for l in self.sweep}
            fit = np.array([i for i in tr if solved[i]])
            fit_all = np.array([i for i in trv if solved[i]])
            fallback = len(fit) < 6
            if fallback:
                fit, fit_all = tr, trv
            self.E[r] = dict(pairs=pairs, cue=cue, xs=xs, ys=ys, tgt=tgt, tr=tr, va=va, trv=trv, te=te, fit=fit,
                             fit_all=fit_all, Z=Z, F=F, P=P, Sz=Sz, Sf=Sf, Sp=Sp, delta=delta, solved=solved)
            rec = dict(cue=cue, pairs=len(pairs), fit_families=sorted({pairs[i][2] for i in tr}),
                       validation_families=sorted({pairs[i][2] for i in va}),
                       test_families=sorted({pairs[i][2] for i in te}), fit=len(tr), validation=len(va), test=len(te),
                       few_shot_hit=float(base_f["hit"].mean()), few_shot_hit_test=float(fhit[te].mean()),
                       solved_share=float(solved.mean()), fallback_to_all=bool(fallback))
            self.res["relations"][r] = rec
            say(f"{r:8s} '{cue}': few-shot solves {rec['few_shot_hit']:.2f}; fit {rec['fit_families']}, "
                f"validation {rec['validation_families']}, test {rec['test_families']}")

    # ------------------------------------------------------------------ operations from outside
    def deltas(self, r, l, fit, query, arm, rank=4):
        e = self.E[r]
        D, X = e["delta"][l], e["Sz"][l]["in"]
        n = len(query)
        if arm == "none":
            return np.zeros((n, self.lm.d), np.float32)
        mean = D[fit].mean(0)
        if arm == "mean":
            return np.repeat(mean[None], n, 0)
        if arm == "random":
            v = self.rng.standard_normal(self.lm.d)
            return np.repeat((v / np.linalg.norm(v) * np.linalg.norm(mean))[None], n, 0)
        if arm == "nearest":
            A = X[fit] / np.linalg.norm(X[fit], axis=1, keepdims=True)
            Bq = X[query] / np.linalg.norm(X[query], axis=1, keepdims=True)
            return D[fit][np.argmax(Bq @ A.T, 1)]
        if arm == "learned":
            lam = choose_lam(X[fit], D[fit], rank)
            return rrr(X[fit], D[fit], X[query], rank, lam)[0]
        if arm == "oracle":
            return D[query]
        raise ValueError(arm)

    def score(self, r, l, query, delta):
        e = self.E[r]
        return self.lm.answer([e["Z"][i] for i in query], [e["tgt"][i] for i in query], layer=l,
                              delta=delta.astype(np.float32))

    def outside(self):
        table, chosen, val = {}, {}, {}
        for r in self.rels:
            e = self.E[r]
            val[r] = {}
            for l in self.sweep:
                vl = self.score(r, l, e["va"], self.deltas(r, l, e["fit"], e["va"], "learned"))["hit"].mean()
                vo = self.score(r, l, e["va"], self.deltas(r, l, e["fit"], e["va"], "oracle"))["hit"].mean()
                val[r][l] = (float(vl), float(vo))
            chosen[r] = max(self.sweep, key=lambda l: (val[r][l][0], val[r][l][1], -l))
            table[r] = {}
            for l in self.sweep:
                table[r][l] = {}
                for arm in ARMS:
                    s = self.score(r, l, e["te"], self.deltas(r, l, e["fit_all"], e["te"], arm))
                    table[r][l][arm] = dict(hit=float(s["hit"].mean()), logp=float(s["logp"].mean()))
            say(f"{r:8s} block {chosen[r]:2d} chosen on validation. Test hit learned/oracle by block: " + "  ".join(
                f"{l}:{table[r][l]['learned']['hit']:.2f}/{table[r][l]['oracle']['hit']:.2f}" for l in self.sweep))
        self.block = chosen
        self.res["outside"] = dict(block=chosen, validation={r: {str(l): v for l, v in d.items()} for r, d in val.items()},
                                   test={r: {str(l): t for l, t in d.items()} for r, d in table.items()})

    # ------------------------------------------------------------------ background
    def background_texts(self):
        lm, a = self.lm, self.a
        half = len(Dt.GEN_PROMPTS) // 2
        gen = lm.say(Dt.GEN_PROMPTS, n=a.gen_tokens)
        texts = [p + g for p, g in zip(Dt.GEN_PROMPTS, gen)]
        self.protect_texts = Dt.PROTECT + texts[:half]
        self.eval_texts = Dt.HELDOUT + texts[half:]
        self.res["generated_examples"] = texts[:3]

    def val_score(self, rels, lib):
        """Validation hit, averaged over the relations at this block, with `lib` on."""
        with self.lm.library(lib):
            return float(np.mean([self.lm.answer([self.E[r]["Z"][i] for i in self.E[r]["va"]],
                                                 [self.E[r]["tgt"][i] for i in self.E[r]["va"]])["hit"].mean()
                                  for r in rels]))

    # ------------------------------------------------------------------ the compile
    def compile(self):
        lm, a = self.lm, self.a
        by = {}
        for r in self.rels:
            by.setdefault(self.block[r], []).append(r)
        self.lib, self.lib_closed, rec = {}, {}, {}
        for b, rels in sorted(by.items()):
            st = lm.states(sum([[self.E[c]["Z"][i] for i in self.E[c]["tr"]] for c in self.rels if c not in rels], []),
                           [b])[b]["in"] if len(rels) < len(self.rels) else np.zeros((0, lm.d))
            Xt = np.concatenate([self.E[r]["Sz"][b]["in"][self.E[r]["fit"]] if b in self.E[r]["Sz"]
                                 else lm.states([self.E[r]["Z"][i] for i in self.E[r]["fit"]], [b])[b]["in"] for r in rels])
            Yt = np.concatenate([self.E[r]["delta"][b][self.E[r]["fit"]] for r in rels])
            bg = [lm.states_all(self.protect_texts, b), st]
            for r in self.rels:
                e = self.E[r]
                bg.append(e["Sp"][b]["in"][e["tr"]])
                bg.append(e["Sf"][b]["in"].reshape(len(e["xs"]), a.demo_sets, -1)[e["tr"]].reshape(-1, lm.d))
            Xb = np.concatenate(bg)
            say(f"block {b}: compiling {rels} ({len(Xt)} cued episodes, {len(Xb)} background states)")
            out = compile_block(lm, b, Xt, Yt, Xb, a.rank * len(rels), a.protect, a.refine,
                                val_fn=lambda dW, rels=rels, b=b: self.val_score(rels, {b: dW}))
            self.lib[b] = out["U"] @ out["V"].T
            self.lib_closed[b] = out["U_closed"] @ out["V"].T
            self.patches = getattr(self, "patches", {})
            self.patches[b] = dict(rels=rels, **{k: out[k] for k in ("U", "V", "Q", "U_closed")})
            wup = float(np.linalg.norm(lm.mlp(b).up_proj.weight.detach().float().cpu().numpy()))
            rec[str(b)] = dict(relations=rels, rank=out["rank"], ridge=out["ridge"], fit_cos=out["fit_cos"],
                               background_leak=out["background_leak"], refine_step_kept=out["step"],
                               validation_by_step=out["val"], loss_by_step=out["trace"],
                               relative_size=float(np.linalg.norm(self.lib[b]) / wup),
                               closed_relative_size=float(np.linalg.norm(self.lib_closed[b]) / wup))
        self.res["compile"] = rec

    def lora(self):
        """Conventional low-rank fine-tuning on the same W_up, the same rank, the same data, by gradient descent
        through the model, with a KL penalty on the same background, stopped on the same validation families."""
        lm, a = self.lm, self.a
        if a.lora_steps <= 0:
            return
        dev = lm.dev
        torch.manual_seed(a.seed)
        params, hooks = {}, []
        for b in self.lib:
            R = self.patches[b]["V"].shape[1]
            m = lm.mlp(b).up_proj.weight.shape[0]
            A = torch.nn.Parameter(torch.zeros(m, R, device=dev))
            Bv = torch.nn.Parameter(torch.randn(lm.d, R, device=dev) / np.sqrt(lm.d))
            params[b] = (A, Bv)
            hooks.append(lm.mlp(b).up_proj.register_forward_hook(
                lambda mod, i, o, A=A, Bv=Bv: o + ((i[0].float() @ Bv) @ A.T).to(o.dtype)))
        frames = [(self.E[r]["Z"][i], self.E[r]["tgt"][i]) for r in self.rels for i in self.E[r]["fit"]]
        base = [x.to(dev) for x in lm.all_logp(self.protect_texts)]
        prot = [torch.tensor([lm.enc(t)], device=dev) for t in self.protect_texts]
        opt = torch.optim.Adam([p for ab in params.values() for p in ab], lr=a.lora_lr)
        lm.model.requires_grad_(False)
        rng = np.random.default_rng(a.seed + 7)
        every = max(a.lora_steps // 10, 1)
        best, vals, losses = None, [], []

        def current():
            return {b: (A.detach() @ Bv.detach().T).cpu().numpy() for b, (A, Bv) in params.items()}
        try:
            for step in range(a.lora_steps + 1):
                if step % every == 0 or step == a.lora_steps:
                    for h in hooks:
                        h.remove()
                    lib = current()
                    v = float(np.mean([self.val_score([r], {self.block[r]: lib[self.block[r]]}) for r in self.rels]))
                    vals.append((step, v))
                    if best is None or v > best[0] + 1e-9:
                        best = (v, step, lib)
                    hooks = [lm.mlp(b).up_proj.register_forward_hook(
                        lambda mod, i, o, A=A, Bv=Bv: o + ((i[0].float() @ Bv) @ A.T).to(o.dtype))
                        for b, (A, Bv) in params.items()]
                if step == a.lora_steps:
                    break
                with torch.enable_grad():
                    pick = rng.choice(len(frames), size=min(24, len(frames)), replace=False)
                    by = {}
                    for k in pick:
                        by.setdefault(len(lm.enc(frames[k][0])), []).append(k)
                    loss = 0.0
                    for ks in by.values():
                        x = torch.tensor([lm.enc(frames[k][0]) for k in ks], device=dev)
                        h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                        lp = torch.log_softmax(lm.model.lm_head(h).float(), -1)
                        loss = loss - lp[torch.arange(len(ks)), torch.tensor([frames[k][1] for k in ks], device=dev)].sum() / len(pick)
                    for k in rng.choice(len(prot), size=min(4, len(prot)), replace=False):
                        h = lm.model.model(input_ids=prot[k], use_cache=False).last_hidden_state[0]
                        lp = torch.log_softmax(lm.model.lm_head(h).float(), -1)
                        loss = loss + a.lora_kl * (base[k].exp() * (base[k] - lp)).sum(-1).mean() / 4
                    if step % every == 0:
                        losses.append((step, float(loss)))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        finally:
            for h in hooks:
                h.remove()
        self.lib_lora = best[2]
        say(f"LoRA: validation {vals[0][1]:.2f} -> best {best[0]:.2f} at step {best[1]} of {a.lora_steps}")
        self.res["lora"] = dict(steps=a.lora_steps, step_kept=best[1], validation_by_step=vals, loss_by_step=losses,
                                relative_size={str(b): float(np.linalg.norm(w) / np.linalg.norm(
                                    lm.mlp(b).up_proj.weight.detach().float().cpu().numpy())) for b, w in best[2].items()})

    # ------------------------------------------------------------------ what it does, and what else it touched
    def evaluate(self, tag, lib):
        lm, a = self.lm, self.a
        res = {}
        with lm.library(lib):
            for r in self.rels:
                e = self.E[r]
                te = e["te"]
                z = lm.answer([e["Z"][i] for i in te], [e["tgt"][i] for i in te])
                f = lm.answer([e["F"][i * a.demo_sets + j] for i in te for j in range(a.demo_sets)],
                              [e["tgt"][i] for i in te for _ in range(a.demo_sets)])
                p = lm.answer([e["P"][i] for i in te], [e["tgt"][i] for i in te])
                wrong = {}
                for c in self.rels:
                    if c != r:
                        wrong[c] = float(lm.answer([Dt.zero(e["xs"][i], Dt.CUES[c]) for i in te],
                                                   [e["tgt"][i] for i in te])["hit"].mean())
                res[r] = dict(cued_hit=float(z["hit"].mean()), few_shot_hit=float(f["hit"].mean()),
                              plain_hit=float(p["hit"].mean()), wrong_cue=wrong,
                              examples=[dict(word=e["xs"][i], want=e["ys"][i], said=z["tops"][k])
                                        for k, i in enumerate(te[:6])])
            held = lm.all_logp(self.eval_texts)
            prot = lm.all_logp(self.protect_texts)
            facts = lm.answer([q for q, _ in Dt.FACTS], [lm.first(ans) for _, ans in Dt.FACTS])
        kl = [float((b.exp() * (b - q)).sum(-1).mean()) for b, q in zip(self.base_held, held)]
        agree = [float((b.argmax(-1) == q.argmax(-1)).float().mean()) for b, q in zip(self.base_held, held)]
        klp = [float((b.exp() * (b - q)).sum(-1).mean()) for b, q in zip(self.base_prot, prot)]
        res["unseen_text"] = dict(kl_mean=float(np.mean(kl)), kl_max=float(np.max(kl)), top1_agree=float(np.mean(agree)))
        res["background_text"] = dict(kl_mean=float(np.mean(klp)))
        res["facts_hit"] = float(facts["hit"].mean())
        res["facts_changed"] = [dict(q=q, want=ans, said=facts["tops"][k][0]) for k, (q, ans) in enumerate(Dt.FACTS)
                                if facts["hit"][k] != self.base_facts["hit"][k]]
        self.res.setdefault("check", {})[tag] = res
        say(f"{tag:14s} cued " + " ".join(f"{r[:4]}:{res[r]['cued_hit']:.2f}" for r in self.rels)
            + f" | unseen-text KL {res['unseen_text']['kl_mean']:.1e} top-1 agree {res['unseen_text']['top1_agree']:.3f}"
            + f" | facts {res['facts_hit']:.2f}")
        return res

    def check(self):
        lm = self.lm
        self.base_held, self.base_prot = lm.all_logp(self.eval_texts), lm.all_logp(self.protect_texts)
        self.base_facts = lm.answer([q for q, _ in Dt.FACTS], [lm.first(ans) for _, ans in Dt.FACTS])
        rng = np.random.default_rng(self.a.seed + 99)
        rand = {}
        for b, dW in self.lib.items():
            R = self.patches[b]["V"].shape[1]
            w = rng.standard_normal((dW.shape[0], R)) @ rng.standard_normal((R, dW.shape[1]))
            rand[b] = w * (np.linalg.norm(dW) / np.linalg.norm(w))
        self.evaluate("before", {})
        self.evaluate("compiled", self.lib)
        self.evaluate("closed form", self.lib_closed)
        self.evaluate("random patch", rand)
        if hasattr(self, "lib_lora"):
            self.evaluate("LoRA", self.lib_lora)
        fid = {}
        with lm.library(self.lib):
            for r in self.rels:
                e, b = self.E[r], self.block[r]
                P = self.patches[b]
                want = e["Sz"][b]["in"][e["te"]] @ P["V"] @ P["Q"].T
                after = lm.states([e["Z"][i] for i in e["te"]], [b])[b]["out"]
                got = after - e["Sz"][b]["out"][e["te"]]
                fid[r] = float(np.mean(np.sum(got * want, 1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1) + 1e-9)))
        self.res["check"]["patch_fidelity_cos"] = fid
        after = lm.all_logp(self.eval_texts)
        self.res["check"]["restored_exactly"] = bool(all(torch.equal(x, y) for x, y in zip(after, self.base_held)))
        say(f"patch fidelity {fid}; restored exactly: {self.res['check']['restored_exactly']}")

    def save(self):
        out = dict(cues=np.array([Dt.CUES[r] for r in self.rels]), relations=np.array(self.rels),
                   rel_block=np.array([self.block[r] for r in self.rels]), model=np.array(self.a.model),
                   blocks=np.array(sorted(self.patches)))
        for b, P in self.patches.items():
            for k in ("U", "V", "Q", "U_closed"):
                out[f"{k}_{b}"] = P[k]
        if hasattr(self, "lib_lora"):
            for b, w in self.lib_lora.items():
                out[f"lora_{b}"] = w.astype(np.float16)
        np.savez_compressed(os.path.join(self.folder, "library.npz"), **out)


def load_library(path, which="compiled"):
    """-> ({block: dW}, info). which: compiled | closed | lora"""
    z = np.load(path)
    lib = {}
    for b in z["blocks"]:
        b = int(b)
        if which == "lora":
            lib[b] = z[f"lora_{b}"].astype(np.float32)
        else:
            lib[b] = (z[f"U_closed_{b}"] if which == "closed" else z[f"U_{b}"]) @ z[f"V_{b}"].T
    info = dict(cues=list(z["cues"]), relations=list(z["relations"]), rel_block=[int(x) for x in z["rel_block"]],
                model=str(z["model"]))
    return lib, info


# ---------------------------------------------------------------------- report
def verdicts(res, rels):
    c, b = res["check"]["compiled"], res["check"]["before"]
    lines = ["Each operation's block was chosen on validation families. Test families were never used for anything else.",
             "", "op        block journey | outside: none rand mean near learn oracle | compiled closed LoRA random | few-shot before->after"]
    for r in rels:
        L_ = str(res["outside"]["block"][r])
        t = res["outside"]["test"][r][L_]
        row = [res["check"][k][r]["cued_hit"] if k in res["check"] else float("nan")
               for k in ("compiled", "closed form", "LoRA", "random patch")]
        lines.append(f"{r:9s} {L_:>4s}  {res['relations'][r]['few_shot_hit_test']:.2f}   |  "
                     + " ".join(f"{t[x]['hit']:.2f}" for x in ARMS)
                     + "  |  " + "  ".join(f"{v:.2f}" for v in row)
                     + f"  |  {b[r]['few_shot_hit']:.2f}->{c[r]['few_shot_hit']:.2f}")
    lines += ["", "What else changed (text never shown to the compiler; facts in ordinary phrasing):"]
    for k in ("compiled", "closed form", "LoRA", "random patch"):
        if k in res["check"]:
            u = res["check"][k]
            lines.append(f"  {k:12s} KL/token {u['unseen_text']['kl_mean']:.1e} (max {u['unseen_text']['kl_max']:.1e}), "
                         f"top token unchanged {u['unseen_text']['top1_agree']:.3f}, facts {u['facts_hit']:.2f} "
                         f"(before {b['facts_hit']:.2f})")
    wc = max(v for r in rels for v in c[r]["wrong_cue"].values()) if len(rels) > 1 else 0.0
    lines += [f"  worst wrong-cue rate with every patch on: {wc:.2f}",
              f"  removing the patches restores the model exactly: {res['check']['restored_exactly']}"]
    return lines


def plots(res, rels, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    names = ["mean", "nearest", "learned", "oracle", "closed form", "compiled", "LoRA", "random patch"]
    names = [n for n in names if n in ARMS or n in res["check"]]
    fig, ax = plt.subplots(figsize=(13, 4))
    w = 0.85 / len(names)
    for k, nm in enumerate(names):
        v = [res["outside"]["test"][r][str(res["outside"]["block"][r])][nm]["hit"] if nm in ARMS
             else res["check"][nm][r]["cued_hit"] for r in rels]
        ax.bar(np.arange(len(rels)) + k * w, v, w, label=nm)
    ax.set_xticks(np.arange(len(rels)) + 0.425 - w / 2)
    ax.set_xticklabels([f"{r}\n'{Dt.CUES[r]}' (block {res['outside']['block'][r]})" for r in rels], fontsize=8)
    ax.set_ylabel("held-out families: right answer")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "compiler.png"), dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    ap.add_argument("--relations", default=",".join(Dt.CUES))
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--demo-sets", type=int, default=3)
    ap.add_argument("--rank", type=int, default=4, help="rank of the patch per operation")
    ap.add_argument("--protect", type=float, default=1.0, help="weight of the background rows vs the cued rows")
    ap.add_argument("--refine", type=int, default=300, help="most refining steps (validation decides); 0: closed form")
    ap.add_argument("--lora-steps", type=int, default=200, help="LoRA control; 0: skip it")
    ap.add_argument("--lora-lr", type=float, default=2e-3)
    ap.add_argument("--lora-kl", type=float, default=1.0)
    ap.add_argument("--gen-tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    a.relations = [r for r in a.relations.split(",") if r in Dt.R]
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.quick = True
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision, dtype=a.dtype)
    if a.quick:
        a.refine, a.lora_steps, a.gen_tokens = min(a.refine, 60), min(a.lora_steps, 20), min(a.gen_tokens, 12)
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + ("_tiny" if a.tiny else "_quick" if a.quick else ""))
    os.makedirs(folder, exist_ok=True)
    st = Study(lm, a, folder)
    st.res["settings"] = dict(vars(a), blocks=lm.n, d=lm.d)
    say(f"{lm.n} blocks; operations tried after blocks {st.sweep}; writing to {folder}")

    def dump():
        with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as f:
            json.dump(st.res, f, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    st.episodes(); dump()
    st.outside(); dump()
    st.background_texts()
    st.compile(); dump()
    st.lora(); dump()
    st.check(); dump()
    st.save()
    st.res["minutes"] = round((time.time() - began) / 60, 1)
    dump()
    lines = verdicts(st.res, st.rels)
    with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    plots(st.res, st.rels, folder)
    print("\n".join(lines))
    print(f"\nEverything is in {folder}. Next: python algebra.py {os.path.join(folder, 'library.npz')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
