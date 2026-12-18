"""Plumbing tests on a random tiny model.   python -m unittest test_compiler"""
import os
import tempfile
import unittest

import numpy as np
import torch

import compiler as C
import data as Dt
import lm as L


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = L.tiny()

    def test_rrr_recovers_a_low_rank_map(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 30))
        W = rng.standard_normal((30, 2)) @ rng.standard_normal((2, 20))
        P, _ = C.rrr(X[:150], X[:150] @ W, X[150:], rank=2, lam=1e-6)
        self.assertLess(np.abs(P - X[150:] @ W).max(), 1e-3)

    def test_family_split_keeps_families_apart(self):
        tr, te = C.family_split(Dt.R["capital"], np.arange(len(Dt.R["capital"])), np.random.default_rng(0), 0.3)
        ftr = {Dt.R["capital"][i][2] for i in tr}
        fte = {Dt.R["capital"][i][2] for i in te}
        self.assertFalse(ftr & fte)
        self.assertTrue(len(te) >= 0.3 * len(Dt.R["capital"]) - 1e-9)

    def test_patch_is_removed_exactly(self):
        w0 = self.lm.mlp(3).up_proj.weight.detach().clone()
        dW = np.random.default_rng(0).standard_normal(tuple(w0.shape))
        with self.lm.patched(3, dW):
            self.assertGreater(float((self.lm.mlp(3).up_proj.weight - w0).abs().max()), 0)
        self.assertTrue(torch.equal(self.lm.mlp(3).up_proj.weight, w0))

    def test_added_delta_changes_only_with_delta(self):
        t = [Dt.zero("hot", "zorp"), Dt.zero("cold", "zorp")]
        tg = [self.lm.first("cold")] * 2
        a = self.lm.answer(t, tg)
        b = self.lm.answer(t, tg, layer=4, delta=np.zeros((2, self.lm.d)))
        c = self.lm.answer(t, tg, layer=4, delta=np.ones((2, self.lm.d)) * 3)
        self.assertTrue(np.allclose(a["logp"], b["logp"]))
        self.assertFalse(np.allclose(a["logp"], c["logp"]))

    def test_up_patch_effect_is_what_the_algebra_says(self):
        """W_up += u v^T changes the MLP output by W_down (g * u (v.x)), g = silu(W_gate x)."""
        m = self.lm.mlp(5)
        x = torch.randn(3, self.lm.d)
        u = torch.randn(m.up_proj.weight.shape[0], 1)
        v = torch.randn(self.lm.d, 1)
        with torch.no_grad():
            before = m(x)
            with self.lm.patched(5, (u @ v.T).numpy()):
                after = m(x)
            want = (m.act_fn(m.gate_proj(x)) * ((x @ v) @ u.T)) @ m.down_proj.weight.T
        self.assertLess(float((after - before - want).abs().max()), 1e-4)

    def test_whole_run_then_algebra_and_try(self):
        import glob
        import algebra
        with tempfile.TemporaryDirectory() as d:
            C.main(["--tiny", "--out", d, "--relations", "opposite,capital,female,young,past,kind"])
            libp = glob.glob(os.path.join(d, "*", "library.npz"))[0]
            lib, info = C.load_library(libp)
            self.assertEqual(len(info["cues"]), 6)
            algebra.main(["--tiny", libp])
            self.assertTrue(os.path.exists(os.path.join(os.path.dirname(libp), "algebra.txt")))


if __name__ == "__main__":
    unittest.main()
