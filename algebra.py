"""ThoughtAlgebra: do compiled operations behave like functions that can be combined?

    python algebra.py runs/<time>/library.npz       after compiler.py; writes algebra.json / algebra.txt beside it
    python algebra.py --tiny <library>              plumbing only

Every answer is fixed by meaning, not by the model, and checked automatically:

    opposite twice      zorp(zorp(hot)) should be hot
    young of female     plim(vurn(bull)) should be calf
    past of opposite    tesk(zorp(buy)) should be sold
    opposite of past    zorp(tesk(buy)) should ALSO be sold (the same meaning in the other order)
    kind of capital     drask(blick(France)) should be city

Ways of doing it:

    prompting, step by step   five examples for each step, the first answer fed back as text (ordinary prompting)
    patches, step by step     the compiled patches, bare frames, the first answer fed back as text
    patches, one pass         both cues in one frame ("Word: bull\nvurn:\nplim:"), no intermediate word anywhere
    prompting, one pass       five examples of the whole composition, in context
    distilled                 a successful two-step computation compiled into ONE new made-up word
                              (skrell = young of female, mivo = past of opposite), scored on held-out items,
                              against a fixed steering vector made from the same episodes

and stability: zorp applied 1 to 4 times in a row (hot, cold, hot, cold ...).

The step-by-step chains compose through a generated word. "Patches, one pass" and "distilled" do not: if they work,
the composition happens inside the residual stream.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import compiler as C
import data as Dt
import lm as L


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm(w):
    return w.strip().lower()


class Algebra:
    def __init__(self, lm, lib, info, a, test_families=None):
        self.lm, self.lib, self.a = lm, lib, a
        self.cue = dict(zip(info["relations"], info["cues"]))
        self.block = dict(zip(info["relations"], info["rel_block"]))
        self.rng = np.random.default_rng(a.seed)
        self.test_families = test_families or {}
        self.res = {}

    def demos(self, op, avoid, k=5):
        pool = [(x, y) for x, y, _ in Dt.R[op] if norm(x) not in avoid and norm(y) not in avoid]
        idx = self.rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[i] for i in idx]

    # ------------------------------------------------------------------ chains through a generated word
    def chain(self, xs, ops, how):
        """Apply ops in order, each step's first generated word fed to the next. -> list of [x, a1, a2, ...]"""
        cur = list(xs)
        path = [[x] for x in xs]
        for op in ops:
            if how == "prompting":
                texts = [Dt.few(w, self.cue[op], self.demos(op, {norm(w), norm(p[0])})) for w, p in zip(cur, path)]
                outs = self.lm.say(texts, n=5)
            else:
                with self.lm.library(self.lib):
                    outs = self.lm.say([Dt.zero(w, self.cue[op]) for w in cur], n=5)
            cur = [L.first_word(o) for o in outs]
            for p, w in zip(path, cur):
                p.append(w)
        return path

    # ------------------------------------------------------------------ one pass
    def one_pass(self, items, ops, lib):
        lm = self.lm
        texts = [f"Word: {x}\n" + "".join(f"{self.cue[o]}:\n" for o in ops[:-1]) + f"{self.cue[ops[-1]]}:"
                 for x, _ in items]
        with lm.library(lib):
            out = lm.answer(texts, [lm.first(acc[0]) for _, acc in items])
        return self._hits(items, out)

    def _hits(self, items, out):
        lm = self.lm
        hit = [int(out["top"][k]) in {lm.first(a) for a in acc} for k, (_, acc) in enumerate(items)]
        return np.array(hit), [o[0][0] if o else "" for o in out["tops"]]

    def prompted_one_pass(self, items, name):
        lm = self.lm
        cue = Dt.NEW_CUES.get(name, "qorb")
        texts = []
        for k, (x, _) in enumerate(items):
            others = [items[j] for j in range(len(items)) if j != k]
            pick = self.rng.choice(len(others), size=min(5, len(others)), replace=False)
            texts.append(Dt.few(x, cue, [(others[j][0], others[j][1][0]) for j in pick]))
        out = lm.answer(texts, [lm.first(acc[0]) for _, acc in items])
        return self._hits(items, out)

    # ------------------------------------------------------------------ one new word for a two-step computation
    def distill(self, name, items, ops, chain_paths):
        lm, a = self.lm, self.a
        cue, b = Dt.NEW_CUES[name], self.block[ops[-1]]
        n = len(items)
        test = np.array([k for k in range(n) if k % 3 == 2])
        train = np.array([k for k in range(n) if k % 3 != 2])
        val = train[::3]
        fit = np.array([k for k in train if k not in val])
        ok = [k for k in fit if norm(chain_paths[k][-1]) in [norm(s) for s in items[k][1]]]
        used = np.array(ok if len(ok) >= 3 else list(fit))
        with lm.library(self.lib):
            mid = [chain_paths[k][-2] or items[k][0] for k in range(n)]
            S_after = lm.states([Dt.zero(mid[k], self.cue[ops[-1]]) for k in range(n)], [b])[b]["out"]
            S_new = lm.states([Dt.zero(x, cue) for x, _ in items], [b])[b]
            Xb = np.concatenate([lm.states_all(Dt.PROTECT, b),
                                 lm.states([Dt.plain(x) for x, _ in items], [b])[b]["in"],
                                 lm.states([Dt.zero(x, self.cue[o]) for x, _ in items for o in ops], [b])[b]["in"]])
        D = S_after - S_new["out"]
        texts = [Dt.zero(x, cue) for x, _ in items]

        def hits(idx, lib):
            if len(idx) == 0:
                return np.zeros(0)
            with lm.library(lib):
                out = lm.answer([texts[k] for k in idx], [lm.first(items[k][1][0]) for k in idx])
            return self._hits([items[k] for k in idx], out)[0]

        def with_patch(dW):
            lib = dict(self.lib)
            lib[b] = lib[b] + dW if b in lib else dW
            return lib
        out = C.compile_block(lm, b, S_new["in"][used], D[used], Xb, a.rank, refine=a.refine,
                              val_fn=lambda dW: float(hits(val, with_patch(dW)).mean()) if len(val) else 0.0,
                              log=say)
        dW = out["U"] @ out["V"].T
        mean = D[used].mean(0)
        with lm.library(self.lib):
            m = lm.answer([texts[k] for k in test], [lm.first(items[k][1][0]) for k in test], layer=b,
                          delta=np.repeat(mean[None], len(test), 0).astype(np.float32))
        r = dict(cue=cue, block=b, episodes=int(len(used)), successful_episodes=int(len(ok)), test_items=int(len(test)),
                 before=float(hits(test, self.lib).mean()), distilled=float(hits(test, with_patch(dW)).mean()),
                 fixed_vector=float(self._hits([items[k] for k in test], m)[0].mean()),
                 refine_step_kept=out["step"],
                 test_words=[items[k][0] for k in test])
        say(f"  distilled '{cue}' ({name}) on {len(test)} held-out items: before {r['before']:.2f}, "
            f"one new word {r['distilled']:.2f}, fixed vector {r['fixed_vector']:.2f} ({len(used)} episodes)")
        return r

    # ------------------------------------------------------------------ the study
    def run(self):
        res = {}
        for name, spec in Dt.COMPOSITES.items():
            ops, items = spec["ops"], spec["items"]
            if not all(o in self.cue for o in ops):
                continue
            xs = [x for x, _ in items]
            r = dict(ops=ops, items=len(items))
            paths = {}
            for how in ("prompting", "patches"):
                p = self.chain(xs, ops, how)
                paths[how] = p
                hit = np.array([norm(pp[-1]) in [norm(s) for s in acc] for pp, (_, acc) in zip(p, items)])
                r[f"{how}, step by step"] = float(hit.mean())
                r[f"{how}, step by step, examples"] = [" -> ".join(pp) for pp in p[:5]]
            h0, said0 = self.one_pass(items, ops, {})
            h1, said1 = self.one_pass(items, ops, self.lib)
            hp, _ = self.prompted_one_pass(items, name)
            r.update({"no patches, one pass": float(h0.mean()), "patches, one pass": float(h1.mean()),
                      "patches, one pass, said": [f"{x} -> {s}" for (x, _), s in zip(items[:5], said1[:5])],
                      "prompting, one pass": float(hp.mean())})
            if name in Dt.NEW_CUES:
                r["distilled"] = self.distill(name, items, ops, paths["patches"])
            res[name] = r
            self.paths = getattr(self, "paths", {})
            self.paths[name] = paths
            say(f"{name:18s} prompting {r['prompting, step by step']:.2f}, patches step-by-step "
                f"{r['patches, step by step']:.2f}, patches one pass {r['patches, one pass']:.2f} "
                f"(no patches {r['no patches, one pass']:.2f}), prompting one pass {r['prompting, one pass']:.2f}")
        if "past of opposite" in res and "opposite of past" in res:
            same = {}
            for how in ("prompting", "patches"):
                a_ = [norm(p[-1]) for p in self.paths["past of opposite"][how]]
                b_ = [norm(p[-1]) for p in self.paths["opposite of past"][how]]
                same[how] = float(np.mean([x == y and x != "" for x, y in zip(a_, b_)]))
            res["order"] = dict(note="past of opposite vs opposite of past: same meaning, other order",
                                same_final_word=same)
            say(f"order: the two orders end on the same word - prompting {same['prompting']:.2f}, "
                f"patches {same['patches']:.2f}")
        res["stability"] = self.stability()
        self.res = res
        return res

    def stability(self, k=4):
        if "opposite" not in self.cue:
            return None
        fams = set(self.test_families.get("opposite", []))
        pairs = [(x, y) for x, y, f in Dt.R["opposite"] if not fams or f in fams]
        xs = [x for x, _ in pairs]
        out = {}
        for how in ("prompting", "patches"):
            p = self.chain(xs, ["opposite"] * k, how)
            out[how] = [float(np.mean([norm(pp[s + 1]) == norm(pairs[i][1] if s % 2 == 0 else pairs[i][0])
                                       for i, pp in enumerate(p)])) for s in range(k)]
            out[f"{how}, examples"] = [" -> ".join(pp) for pp in p[:4]]
        say(f"zorp applied 1..{k} times, right at each step - prompting {out['prompting']}, patches {out['patches']}")
        return out


def report(res):
    lines = ["Composition: final answer right (automatic check against meaning)", "",
             "composition          prompt-steps patch-steps | one pass: none patches prompting | distilled (fixed vector)"]
    for name, r in res.items():
        if not isinstance(r, dict) or "ops" not in r:
            continue
        d = r.get("distilled")
        dd = f"{d['distilled']:.2f} ({d['fixed_vector']:.2f}) on {d['test_items']}" if d else "-"
        lines.append(f"{name:20s} {r['prompting, step by step']:.2f}        {r['patches, step by step']:.2f}       |"
                     f"           {r['no patches, one pass']:.2f}  {r['patches, one pass']:.2f}    "
                     f"{r['prompting, one pass']:.2f}      | {dd}")
    if "order" in res:
        lines.append(f"\nsame final word in both orders: {res['order']['same_final_word']}")
    if res.get("stability"):
        lines.append(f"zorp repeated (right at step 1..4): prompting {res['stability']['prompting']}, "
                     f"patches {res['stability']['patches']}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--refine", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    began = time.time()
    lib, info = C.load_library(a.library)
    folder = os.path.dirname(os.path.abspath(a.library))
    tf = None
    rj = os.path.join(folder, "results.json")
    if os.path.exists(rj):
        with open(rj, encoding="utf-8") as f:
            tf = {r: v["test_families"] for r, v in json.load(f)["relations"].items()}
    if a.tiny:
        lm = L.tiny()
        a.refine = min(a.refine, 20)
    else:
        say(f"loading {info['model']} ...")
        lm = L.load(info["model"])
    say(f"library: {len(lib)} patch(es) on blocks {sorted(lib)}; cues {info['cues']}")
    alg = Algebra(lm, lib, info, a, tf)
    res = alg.run()
    res["minutes"] = round((time.time() - began) / 60, 1)
    with open(os.path.join(folder, "algebra.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    lines = report(res)
    with open(os.path.join(folder, "algebra.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {folder} (algebra.json, algebra.txt)")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
