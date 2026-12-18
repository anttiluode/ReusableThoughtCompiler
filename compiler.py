"""ReusableThoughtCompiler: find an operation in the model's own episodes, test it from outside, then compile it
into the weights as a reversible patch and check what else it touched.

    python compiler.py              the whole thing, one command; writes runs/<time>/
    python compiler.py --quick      fewer layers, to see that it runs
    python compiler.py --tiny       random tiny model, plumbing only

THE EPISODE. "Word: hot\nzorp:" means nothing to the model: zorp is a made-up word. Shown five examples first
("Word: big\nzorp: small" ...), it works out that zorp means the opposite and answers "cold". That in-context
journey changes the state at the answer position. Its change, at block L:

    Delta(x) = state after the journey - state of the bare frame

THE OPERATION, FROM OUTSIDE. Add something to the bare frame's state at block L and see if the model now answers
correctly, on words from whole families never used for fitting (other continents, other kinds of opposites, other
categories). Arms:

    none          the bare frame
    random        a random direction as long as the mean Delta
    mean          the mean Delta of the training episodes (one fixed steering vector per operation)
    nearest       the Delta of the most similar training episode (memory-of-memories retrieval)
    learned       a low-rank linear map from the bare state to Delta (state-dependent)
    oracle        this word's own Delta (the journey itself, written in at one block: the ceiling)

THE COMPILE. One patch for all six operations, on W_up of one block, found in closed form:

    1. Reduced-rank ridge from the MLP input x to the wanted change: Delta for cued bare frames, ZERO for
       background (the plain "Result:" frame, the few-shot frames, every position of ordinary sentences).
       So the detectors V read the cue and stay silent elsewhere:  wanted(x) = Q (V^T x)
    2. The MLP's output is W_down (g * W_up x), with g = silu(W_gate x). With W_up -> W_up + U V^T it changes by
       W_down diag(g) U (V^T x). With g at its mean over cued states, solve W_down diag(g) U = Q for the smallest
       U. Exact for the up path; the only approximation is g.
    3. dW_up = U V^T, rank 4 per operation. Added in place, removed exactly.

Then measured: the cued answers on held-out families, the same with the wrong cue, the few-shot frames, the plain
frame, ordinary sentences (KL per token), a random patch of the same size, and that removing it restores the model
bit for bit.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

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
    A = np.linalg.solve(K + lam * s * np.eye(len(K)), Yc)            # [n, dy]
    B = Xc.T @ A                                                     # [dx, dy]
    fit = Xc @ B
    _, _, Vt = np.linalg.svd(fit, full_matrices=False)
    Q = Vt[:min(rank, len(Vt))].T                                    # [dy, r]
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


def split(pairs, rng, how, share):
    """-> (train idx, test idx). family: whole families go to test until it holds `share` of the pairs."""
    n = len(pairs)
    if how == "random":
        p = rng.permutation(n)
        k = max(int(round(share * n)), 2)
        return np.sort(p[k:]), np.sort(p[:k])
    fams = sorted({f for _, _, f in pairs})
    rng.shuffle(fams)
    test, cnt = [], 0
    for f in fams:
        if cnt >= share * n or len(test) >= len(fams) - 1:
            break
        test.append(f)
        cnt += sum(1 for p in pairs if p[2] == f)
    te = np.array([i for i, p in enumerate(pairs) if p[2] in test])
    tr = np.array([i for i, p in enumerate(pairs) if p[2] not in test])
    return tr, te


# ---------------------------------------------------------------------- the study
class Study:
    def __init__(self, lm, a, folder):
        self.lm, self.a, self.folder = lm, a, folder
        self.rng = np.random.default_rng(a.seed)
        self.rels = [r for r in a.relations if r in Dt.R]
        f = (0.18, 0.29, 0.39, 0.5, 0.61, 0.71) if not a.quick else (0.29, 0.5)
        self.sweep = sorted({min(max(int(round(lm.n * x)), 1), lm.n - 2) for x in f})
        self.res = dict(sweep=self.sweep, relations={})
        self.E = {}

    # ------------------------------------------------------------------ episodes
    def episodes(self):
        lm, a = self.lm, self.a
        for r in self.rels:
            pairs, cue = Dt.R[r], Dt.CUES[r]
            tr, te = split(pairs, self.rng, a.split, a.test_share)
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            tgt = [lm.first(y) for y in ys]
            demos = []
            for i in range(len(pairs)):
                pool = [j for j in tr if j != i]
                demos.append([[(xs[j], ys[j]) for j in self.rng.choice(pool, size=min(a.shots, len(pool)),
                                                                       replace=False)]
                              for _ in range(a.demo_sets)])
            Z = [Dt.zero(x, cue) for x in xs]
            F = [Dt.few(xs[i], cue, d) for i in range(len(xs)) for d in demos[i]]
            P = [Dt.plain(x) for x in xs]
            Ftgt = [tgt[i] for i in range(len(xs)) for _ in range(a.demo_sets)]
            base_z = lm.answer(Z, tgt)
            base_f = lm.answer(F, Ftgt)
            base_p = lm.answer(P, tgt)
            fhit = base_f["hit"].reshape(len(xs), a.demo_sets).mean(1)
            solved = fhit >= 2 / 3
            Sz, Sf, Sp = lm.states(Z, self.sweep), lm.states(F, self.sweep), lm.states(P, self.sweep)
            delta = {l: Sf[l]["out"].reshape(len(xs), a.demo_sets, -1).mean(1) - Sz[l]["out"] for l in self.sweep}
            fit = np.array([i for i in tr if solved[i]])
            fallback = len(fit) < 6
            if fallback:
                fit = tr
            self.E[r] = dict(pairs=pairs, cue=cue, xs=xs, ys=ys, tgt=tgt, tr=tr, te=te, fit=fit, Z=Z, F=F, P=P,
                             Ftgt=Ftgt, Sz=Sz, Sf=Sf, Sp=Sp, delta=delta, solved=solved, base_z=base_z,
                             base_f=base_f, base_p=base_p)
            rec = dict(cue=cue, pairs=len(pairs), train=len(tr), test=len(te),
                       test_families=sorted({pairs[i][2] for i in te}),
                       few_shot_hit=float(base_f["hit"].mean()), few_shot_hit_test=float(fhit[te].mean()),
                       solved_share=float(solved.mean()), fit_episodes=int(len(fit)), fallback_to_all=bool(fallback),
                       bare_hit_test=float(base_z["hit"][te].mean()), plain_hit_test=float(base_p["hit"][te].mean()))
            self.res["relations"][r] = rec
            say(f"{r:8s} cue '{cue}': journey (few-shot) solves {rec['few_shot_hit']:.2f}, bare frame "
                f"{rec['bare_hit_test']:.2f} on test families {rec['test_families']}")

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
        out = self.lm.answer([e["Z"][i] for i in query], [e["tgt"][i] for i in query], layer=l,
                             delta=delta.astype(np.float32))
        return out

    def outside(self):
        """Every arm at every block: choose the block on a validation part of the TRAINING families, report test."""
        a = self.a
        val_score = {l: [] for l in self.sweep}
        table = {}
        for r in self.rels:
            e = self.E[r]
            fit = e["fit"]
            p = self.rng.permutation(fit)
            nv = max(len(fit) // 3, 2)
            va, fi = p[:nv], p[nv:]
            for l in self.sweep:
                d = self.deltas(r, l, fi, va, "learned")
                val_score[l].append(self.score(r, l, va, d)["hit"].mean())
            table[r] = {}
            for l in self.sweep:
                table[r][l] = {}
                for arm in ARMS:
                    d = self.deltas(r, l, fit, e["te"], arm)
                    s = self.score(r, l, e["te"], d)
                    table[r][l][arm] = dict(hit=float(s["hit"].mean()), logp=float(s["logp"].mean()),
                                            hit_solved=float(s["hit"][e["solved"][e["te"]]].mean())
                                            if e["solved"][e["te"]].any() else None)
            say(f"{r:8s} test hit by block (learned / mean / oracle): " + "  ".join(
                f"{l}:{table[r][l]['learned']['hit']:.2f}/{table[r][l]['mean']['hit']:.2f}/{table[r][l]['oracle']['hit']:.2f}"
                for l in self.sweep))
        vs = {l: float(np.mean(v)) for l, v in val_score.items()}
        self.L = max(self.sweep, key=lambda l: (vs[l], -l))
        say(f"block chosen on validation (training families only): {self.L}   {vs}")
        self.res["outside"] = dict(validation_hit_by_block={str(l): v for l, v in vs.items()}, block=self.L,
                                   test={r: {str(l): t for l, t in d.items()} for r, d in table.items()})

    # ------------------------------------------------------------------ the compile
    def compile(self):
        lm, a, l = self.lm, self.a, self.L
        Xs, Ys, owner = [], [], []
        for r in self.rels:
            e = self.E[r]
            Xs.append(e["Sz"][l]["in"][e["fit"]])
            Ys.append(e["delta"][l][e["fit"]])
            owner += [r] * len(e["fit"])
        Xt, Yt = np.concatenate(Xs), np.concatenate(Ys)
        bg = [lm.states_all(Dt.NEUTRAL, l)]
        for r in self.rels:
            e = self.E[r]
            bg.append(e["Sp"][l]["in"][e["tr"]])
            bg.append(e["Sf"][l]["in"].reshape(len(e["xs"]), a.demo_sets, -1)[e["tr"]].reshape(-1, lm.d))
        Xb = np.concatenate(bg)
        w = np.sqrt(a.protect * len(Xt) / len(Xb))            # background rows weighted to `protect` x the cued rows
        X = np.concatenate([Xt, w * Xb])
        Y = np.concatenate([Yt, np.zeros((len(Xb), lm.d))])
        R = a.rank * len(self.rels)
        best = None
        for lam in (1e-2, 1e-1, 1.0):
            _, (B, Q, _, _) = rrr(X, Y, X[:1], R, lam, intercept=False)
            want = Xt @ B @ Q
            fid = float(np.mean(np.sum(want @ Q.T * Yt, 1) / (np.linalg.norm(want, axis=1) * np.linalg.norm(Yt, axis=1) + 1e-9)))
            leak = float(np.linalg.norm(Xb @ B @ Q, axis=1).mean() / np.linalg.norm(Yt, axis=1).mean())
            if best is None or fid - leak > best[0]:
                best = (fid - leak, lam, B, Q, fid, leak)
        _, lam, B, Q, fid, leak = best
        V = B @ Q                                                 # [d, R] detectors on the MLP input
        g = lm.gate(l, Xt).mean(0)                                # [m]
        Wd = lm.down(l)                                           # [d, m]
        Ag = Wd * g[None]                                         # W_down diag(g)
        M = Ag @ Ag.T
        U = (Ag.T @ np.linalg.solve(M + 1e-4 * np.trace(M) / lm.d * np.eye(lm.d), Q))   # [m, R]
        Wup = np.linalg.norm(lm.mlp(l).up_proj.weight.detach().float().cpu().numpy())
        closed = U @ V.T
        rec = dict(block=l, rank=R, ridge=lam, fit_cos=fid, background_leak=leak,
                   closed_relative_size=float(np.linalg.norm(closed) / Wup))
        say(f"compiled at block {l}: rank {R}, ridge {lam}, cued fit cos {fid:.2f}, background leak {leak:.3f}, "
            f"closed form |dW|/|W_up| {rec['closed_relative_size']:.4f}")
        self.patch = dict(U=U.astype(np.float32), V=V.astype(np.float32), Q=Q.astype(np.float32), layer=l)
        refined = None
        if a.refine > 0:
            U2, trace = self.refine(l, U, V, Xt, Yt, Xb, w ** 2)
            refined = U2 @ V.T
            rec.update(refine_steps=a.refine, refine_loss_start=trace[0], refine_loss_end=trace[-1],
                       refined_relative_size=float(np.linalg.norm(refined) / Wup))
            say(f"refined the actuators U with the real gates ({a.refine} steps): relative error "
                f"{trace[0]:.3f} -> {trace[-1]:.3f}, |dW|/|W_up| {rec['refined_relative_size']:.4f}")
            self.patch["U_refined"] = U2.astype(np.float32)
        self.res["compile"] = rec
        return closed, refined

    def refine(self, l, U0, V, Xt, Yt, Xb, wb):
        """The closed form used the MEAN gate. Each state has its own gate g(x), and the patch's real effect is
        W_down (g(x) * U V^T x), linear in U. Fit U to that exact effect: the wanted change on cued states, zero on
        the background. V (the detectors) stays as compiled. A small least-squares fit of the patch, not of Qwen."""
        import torch
        lm = self.lm
        X = np.concatenate([Xt, Xb])
        T = np.concatenate([Yt, np.zeros((len(Xb), lm.d))])
        wt = np.concatenate([np.ones(len(Xt)), np.full(len(Xb), wb)])
        dev = lm.dev
        G = torch.as_tensor(lm.gate(l, X), device=dev)
        S = torch.as_tensor(X @ V, device=dev, dtype=torch.float32)
        Tt = torch.as_tensor(T, device=dev, dtype=torch.float32)
        Wt = torch.as_tensor(wt, device=dev, dtype=torch.float32)
        Wd = torch.as_tensor(lm.down(l), device=dev)
        U = torch.nn.Parameter(torch.as_tensor(U0, device=dev, dtype=torch.float32).clone())
        norm = float((Wt * (Tt ** 2).sum(1)).sum())
        opt = torch.optim.Adam([U], lr=float(U.detach().abs().mean()) * 0.05 + 1e-8)
        trace = []
        for step in range(self.a.refine + 1):
            pred = (G * (S @ U.T)) @ Wd.T
            loss = (Wt * ((pred - Tt) ** 2).sum(1)).sum() / norm
            if step % max(self.a.refine // 10, 1) == 0 or step == self.a.refine:
                trace.append(float(loss))
            if step == self.a.refine:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        return U.detach().cpu().numpy(), trace

    def check(self, closed, refined):
        lm, a, l = self.lm, self.a, self.L
        dW = refined if refined is not None else closed
        rng = np.random.default_rng(a.seed + 99)
        R = self.patch["U"].shape[1]
        Ur, Vr = rng.standard_normal(self.patch["U"].shape), rng.standard_normal(self.patch["V"].shape)
        dR = Ur @ Vr.T
        dR *= np.linalg.norm(dW) / np.linalg.norm(dR)
        base_neutral = lm.all_logp(Dt.NEUTRAL)
        out = {}

        def measure(tag, ctx):
            res = {}
            with ctx:
                neutral = lm.all_logp(Dt.NEUTRAL)
                for r in self.rels:
                    e = self.E[r]
                    te = e["te"]
                    z = lm.answer([e["Z"][i] for i in te], [e["tgt"][i] for i in te])
                    f = lm.answer([e["F"][i * a.demo_sets + j] for i in te for j in range(a.demo_sets)],
                                  [e["tgt"][i] for i in te for _ in range(a.demo_sets)])
                    p = lm.answer([e["P"][i] for i in te], [e["tgt"][i] for i in te])
                    wrong = []
                    for c in self.rels:
                        if c != r:
                            w_ = lm.answer([Dt.zero(e["xs"][i], Dt.CUES[c]) for i in te], [e["tgt"][i] for i in te])
                            wrong.append(w_["hit"].mean())
                    res[r] = dict(cued_hit=float(z["hit"].mean()), cued_logp=float(z["logp"].mean()),
                                  few_shot_hit=float(f["hit"].mean()), plain_hit=float(p["hit"].mean()),
                                  wrong_cue_gives_this_answer=float(np.mean(wrong)) if wrong else None,
                                  examples=[dict(word=e["xs"][i], want=e["ys"][i], said=z["tops"][k])
                                            for k, i in enumerate(te[:5])])
            kl = [float((b.exp() * (b - p_)).sum(-1).mean()) for b, p_ in zip(base_neutral, neutral)]
            res["neutral_kl_per_token"] = dict(mean=float(np.mean(kl)), max=float(np.max(kl)))
            out[tag] = res
            say(f"{tag:14s} cued hit " + "  ".join(f"{r}:{res[r]['cued_hit']:.2f}" for r in self.rels)
                + f"   few-shot " + " ".join(f"{res[r]['few_shot_hit']:.2f}" for r in self.rels)
                + f"   neutral KL {res['neutral_kl_per_token']['mean']:.2e}")

        import contextlib
        measure("before", contextlib.nullcontext())
        measure("compiled", lm.patched(l, dW))
        if refined is not None:
            measure("closed form", lm.patched(l, closed))
        measure("random patch", lm.patched(l, dR))
        # the compiled operation applied from outside, exactly as fitted (what the patch tries to be)
        ext = {}
        for r in self.rels:
            e = self.E[r]
            X = e["Sz"][l]["in"][e["te"]]
            d = X @ self.patch["V"] @ self.patch["Q"].T
            ext[r] = float(self.score(r, l, e["te"], d)["hit"].mean())
        out["compiled, applied from outside"] = ext
        # fidelity: does the patch change the block's output the way it was meant to
        fid = {}
        for r in self.rels:
            e = self.E[r]
            te = e["te"]
            want = e["Sz"][l]["in"][te] @ self.patch["V"] @ self.patch["Q"].T
            with lm.patched(l, dW):
                after = lm.states([e["Z"][i] for i in te], [l])[l]["out"]
            got = after - e["Sz"][l]["out"][te]
            fid[r] = float(np.mean(np.sum(got * want, 1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1) + 1e-9)))
        out["patch_fidelity_cos"] = fid
        after = lm.all_logp(Dt.NEUTRAL)
        out["restored_exactly"] = bool(all(float((a_ - b_).abs().max()) == 0.0 for a_, b_ in zip(after, base_neutral)))
        say(f"from outside: {ext}   patch fidelity: {fid}   restored exactly: {out['restored_exactly']}")
        self.res["check"] = out

    def save(self):
        np.savez_compressed(os.path.join(self.folder, "library.npz"), cues=np.array([Dt.CUES[r] for r in self.rels]),
                            relations=np.array(self.rels), model=np.array(self.a.model), **self.patch)


def verdicts(res, rels):
    L_ = res["outside"]["block"]
    lines = [f"Block {L_} (chosen on training families only). Test families were never used for fitting.", ""]
    lines.append("relation   journey  | outside: none random mean nearest learned oracle | compiled  wrong-cue  few-shot before->after")
    c, b = res["check"]["compiled"], res["check"]["before"]
    for r in rels:
        t = res["outside"]["test"][r][str(L_)]
        lines.append(f"{r:9s}  {res['relations'][r]['few_shot_hit_test']:.2f}     |          "
                     + " ".join(f"{t[a]['hit']:.2f}" for a in ARMS)
                     + f"  |   {c[r]['cued_hit']:.2f}      {c[r]['wrong_cue_gives_this_answer']:.2f}      "
                       f"{b[r]['few_shot_hit']:.2f}->{c[r]['few_shot_hit']:.2f}")
    if "closed form" in res["check"]:
        cf = res["check"]["closed form"]
        lines += ["", "closed form only (mean gate, no fitting at all): cued hit " + " ".join(f"{r}:{cf[r]['cued_hit']:.2f}" for r in rels)
                  + f", neutral KL {cf['neutral_kl_per_token']['mean']:.2e}"]
    rp = res["check"]["random patch"]
    lines += ["", f"ordinary sentences, KL per token: compiled {c['neutral_kl_per_token']['mean']:.2e} "
                  f"(max {c['neutral_kl_per_token']['max']:.2e}), random patch of the same size "
                  f"{rp['neutral_kl_per_token']['mean']:.2e}",
              "random patch, cued hit: " + " ".join(f"{r}:{rp[r]['cued_hit']:.2f}" for r in rels),
              f"removing the patch restores the model exactly: {res['check']['restored_exactly']}"]
    return lines


def plots(res, rels, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    L_ = str(res["outside"]["block"])
    names = list(ARMS) + [n for n in ("closed form", "compiled", "random patch") if n in res["check"]]
    fig, ax = plt.subplots(figsize=(12, 4))
    w = 0.85 / len(names)
    for k, nm in enumerate(names):
        v = [res["outside"]["test"][r][L_][nm]["hit"] if nm in ARMS else res["check"][nm][r]["cued_hit"] for r in rels]
        ax.bar(np.arange(len(rels)) + k * w, v, w, label=nm)
    ax.set_xticks(np.arange(len(rels)) + 0.425 - w / 2)
    ax.set_xticklabels([f"{r}\n'{Dt.CUES[r]}'" for r in rels])
    ax.set_ylabel("held-out families: right answer")
    ax.set_title(f"one made-up word per operation, block {L_}")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "compiler.png"), dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    ap.add_argument("--relations", default=",".join(Dt.CUES))
    ap.add_argument("--split", default="family", choices=("family", "random"))
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--demo-sets", type=int, default=3)
    ap.add_argument("--rank", type=int, default=4, help="rank of the patch per operation")
    ap.add_argument("--protect", type=float, default=1.0, help="weight of the background rows vs the cued rows")
    ap.add_argument("--refine", type=int, default=300,
                    help="steps fitting the actuators U to the real per-state gates; 0: closed form only")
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
    closed, refined = st.compile(); dump()
    st.check(closed, refined); dump()
    st.save()
    st.res["minutes"] = round((time.time() - began) / 60, 1)
    dump()
    lines = verdicts(st.res, st.rels)
    with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    plots(st.res, st.rels, folder)
    print("\n".join(lines))
    print(f"\nEverything is in {folder} (results.json, report.txt, compiler.png, library.npz). "
          f"Try it: python try.py {os.path.join(folder, 'library.npz')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
