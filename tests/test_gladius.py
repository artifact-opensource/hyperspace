import importlib.util
import unittest
from pathlib import Path

import numpy as np

from prototype.gladius_v7.config import (ModelConfig, MoEConfig, count_parameters,
                                         estimate_training_memory_gb, load_config)
from prototype.gladius_v7.model.moe_routing import expert_capacity, load_balance_loss, route_assignments

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "prototype" / "gladius_v7" / "config"
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestConfigAndSizing(unittest.TestCase):
    def test_reference_config_size_and_memory(self):
        cfg = load_config(CFG / "v7.yaml")
        total = count_parameters(cfg)["total"]
        self.assertAlmostEqual(total / 1e9, 2.75, delta=0.02)
        mem = estimate_training_memory_gb(cfg, 8, 1024)
        self.assertGreater(mem["total_GB"], 40)          # does not fit a 4 GB GPU (nor a 24 GB one)

    def test_small_config_fits_a_4gb_card(self):
        cfg = load_config(CFG / "v7_small.yaml")
        self.assertLess(count_parameters(cfg)["total"] / 1e6, 150)
        self.assertLess(estimate_training_memory_gb(cfg, 4, 1024)["total_GB"], 3.6)

    def test_invalid_configs_rejected(self):
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_heads=12)
        with self.assertRaises(ValueError):
            ModelConfig(moe=MoEConfig(num_experts=2, top_k=4))

    def test_moe_layer_placement(self):
        cfg = ModelConfig(n_layers=12, d_model=64, n_heads=4)
        self.assertEqual([i for i in range(12) if cfg.is_moe_layer(i)], [0, 4, 8])


class TestRoutingReference(unittest.TestCase):
    def brute_force(self, topi, E, cap):
        q = {e: [] for e in range(E)}
        for t in range(topi.shape[0]):
            for s in range(topi.shape[1]):
                e = int(topi[t, s])
                if len(q[e]) < cap:
                    q[e].append((t, s))
        return q

    def test_matches_brute_force_and_respects_capacity(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            T, E, k = int(rng.integers(5, 80)), int(rng.integers(2, 9)), 2
            topi = np.stack([rng.permutation(E)[:k] for _ in range(T)])
            cap = expert_capacity(T, k, E, float(rng.choice([0.5, 1.0, 1.25, 2.0])))
            got, counts = route_assignments(topi, E, cap)
            ref = self.brute_force(topi, E, cap)
            for e in range(E):
                self.assertEqual(list(zip(got[e][0].tolist(), got[e][1].tolist())), ref[e])
                self.assertLessEqual(len(got[e][0]), cap)
            self.assertEqual(counts.sum(), T * k)

    def test_capacity_actually_drops_when_tight(self):
        topi = np.zeros((20, 1), dtype=int)                    # everyone wants expert 0
        got, _ = route_assignments(topi, 4, expert_capacity(20, 1, 4, 1.0))
        self.assertEqual(len(got[0][0]), 5)                    # 20 tokens, capacity 5

    def test_aux_loss_is_one_when_balanced_and_larger_when_collapsed(self):
        E, T = 4, 400
        probs = np.full((T, E), 1 / E)
        topi = np.stack([np.arange(T) % E, (np.arange(T) + 1) % E], axis=1)
        self.assertAlmostEqual(load_balance_loss(probs, topi, E), 1.0, places=9)
        collapsed = np.zeros((T, E)); collapsed[:, 0] = 1
        self.assertGreater(load_balance_loss(collapsed, np.zeros((T, 2), int), E), 3.5)


class TestSourceRegressions(unittest.TestCase):
    src = (ROOT / "prototype/gladius_v7/model/gladius_v7.py").read_text()
    moe = (ROOT / "prototype/gladius_v7/model/moe.py").read_text()

    def test_moe_is_residual(self):
        self.assertIn("x = x + m", self.src)
        self.assertNotIn('x = layer["moe"](x)', self.src)

    def test_attention_is_causal_and_has_positions(self):
        self.assertIn("is_causal=True", self.src)
        self.assertIn("apply_rope", self.src)

    def test_moe_no_per_token_python_loop(self):
        self.assertNotIn("for j, e in enumerate(idx)", self.moe)
        self.assertIn("expert_capacity", self.moe)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTorchModel(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(0)
        self.cfg = ModelConfig(vocab_size=101, d_model=32, n_layers=4, n_heads=4, dim_feedforward=64,
                               max_seq_len=32, moe=MoEConfig(num_experts=4, expert_ffn_dim=48, top_k=2,
                                                             capacity_factor=8.0),
                               dropout=0.0, attention_dropout=0.0, gradient_checkpointing=False)

    def model(self):
        from prototype.gladius_v7.model.gladius_v7 import GLADIUSv7
        return GLADIUSv7(self.cfg).eval()

    def test_parameter_count_formula_is_exact(self):
        m = self.model()
        self.assertEqual(sum(p.numel() for p in m.parameters()), count_parameters(self.cfg)["total"])

    def test_forward_shapes_and_loss(self):
        m = self.model()
        ids = self.torch.randint(0, 101, (2, 16))
        out = m(ids, labels=ids)
        self.assertEqual(tuple(out["logits"].shape), (2, 16, 101))
        self.assertTrue(self.torch.isfinite(out["loss"]))
        self.assertAlmostEqual(out["lm_loss"].item(), np.log(101), delta=0.5)   # near-uniform at init

    def test_causality(self):
        m = self.model()
        ids = self.torch.randint(0, 101, (1, 16))
        ids2 = ids.clone(); ids2[0, -1] = (ids2[0, -1] + 1) % 101
        with self.torch.no_grad():
            a, b = m(ids)["logits"], m(ids2)["logits"]
        self.assertTrue(self.torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5))

    def test_moe_matches_per_token_reference(self):
        from prototype.gladius_v7.model.moe import MoE
        moe = MoE(16, 4, 24, top_k=2, capacity_factor=8.0).eval()
        x = self.torch.randn(2, 5, 16)
        out, aux = moe(x)
        flat = x.reshape(-1, 16)
        probs = self.torch.softmax(moe.gate(flat), -1)
        ref = self.torch.zeros_like(flat)
        for t in range(flat.shape[0]):
            v, i = probs[t].topk(2)
            v = v / v.sum()
            for w, e in zip(v, i):
                ref[t] += w * moe.experts[int(e)](flat[t:t + 1])[0]
        self.assertTrue(self.torch.allclose(out.reshape(-1, 16), ref, atol=1e-5))
        self.assertGreater(aux.item(), 0.9)

    def test_moe_drops_when_capacity_tight(self):
        from prototype.gladius_v7.model.moe import MoE
        moe = MoE(16, 4, 24, top_k=1, capacity_factor=0.25).eval()
        with self.torch.no_grad():
            moe.gate.weight.zero_(); moe.gate.bias.copy_(self.torch.tensor([5., 0, 0, 0]))
        out, _ = moe(self.torch.randn(1, 32, 16))
        self.assertGreater(moe.last_dropped_fraction, 0.5)
        self.assertEqual(int((out.abs().sum(-1) == 0).sum()), 32 - 2)       # capacity = ceil(.25*32/4) = 2

    def test_overfits_one_batch(self):
        m = self.model().train()
        opt = self.torch.optim.AdamW(m.parameters(), lr=3e-3)
        ids = self.torch.randint(0, 101, (4, 16))
        first = None
        for _ in range(80):
            loss = m(ids, labels=ids)["loss"]
            if first is None:
                first = loss.item()
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertLess(loss.item(), first * 0.8)

    def test_gac_runtime_wraps_v7(self):
        import sys
        sys.path.insert(0, str(ROOT / "resources"))
        from gac.runtime import GaCRuntime
        m = self.model()
        ids = self.torch.randint(0, 101, (1, 16))
        with self.torch.no_grad():
            before = m(ids)["logits"]
            GaCRuntime().wrap_model(m)
            after = m(ids)["logits"]
        n_attn = sum(hasattr(x, "set_attention_impl") for x in m.modules())
        self.assertEqual(n_attn, self.cfg.n_layers)
        self.assertTrue(self.torch.allclose(before, after, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
