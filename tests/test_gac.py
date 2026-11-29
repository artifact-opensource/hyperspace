import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAC = ROOT / "resources" / "gac"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, GAC / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


k = _load("kernels")
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestKernels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_online_softmax_matches_stable(self):
        x = self.rng.standard_normal((6, 777)) * 8
        np.testing.assert_allclose(k.softmax_online(x, 50), k.softmax_stable(x), atol=1e-12)
        self.assertIs(k.softmax_fused, k.softmax_stable)      # historical alias, documented as not fused

    def test_strassen_exact_any_shape(self):
        for shp in ((64, 64, 64), (70, 130, 90), (33, 5, 47), (257, 257, 257)):
            A = self.rng.standard_normal(shp[:2]); B = self.rng.standard_normal(shp[1:])
            np.testing.assert_allclose(k.matmul_strassen(A, B, 16), A @ B, atol=1e-8)
        with self.assertRaises(ValueError):
            k.matmul_strassen(np.ones((2, 3)), np.ones((4, 2)))

    def test_sparse_equals_dense_when_all_blocks_selected(self):
        Q, K, V = (self.rng.standard_normal((100, 16)) for _ in range(3))
        for causal in (False, True):
            np.testing.assert_allclose(k.attention_block_sparse(Q, K, V, 32, 99, causal=causal),
                                       k.attention_dense(Q, K, V, causal=causal), atol=1e-12)

    def test_sparse_causal_has_no_future_leak(self):
        Q, K, V = (self.rng.standard_normal((96, 16)) for _ in range(3))
        K2, V2 = K.copy(), V.copy(); K2[-1] += 9; V2[-1] += 9
        a = k.attention_block_sparse(Q, K, V, 16, 3, causal=True)
        b = k.attention_block_sparse(Q, K2, V2, 16, 3, causal=True)
        np.testing.assert_array_equal(a[:-1], b[:-1])

    def test_sparse_is_approximate_and_error_is_reported(self):
        Q, K, V = (self.rng.standard_normal((512, 64)).astype(np.float32) for _ in range(3))
        err = k.attention_error(k.attention_block_sparse(Q, K, V, 32, 4), k.attention_dense(Q, K, V))
        self.assertGreater(err, 0.1)        # on i.i.d. data it is NOT a good approximation: say so

    def test_compression_packing_roundtrip(self):
        x = self.rng.standard_normal((64, 33)).astype(np.float32)
        for bits, ratio in ((1, 32), (2, 16), (4, 8), (8, 4)):
            q, m = k.compress_activations(x, bits)
            y = k.decompress_activations(q, m)
            self.assertEqual(y.shape, x.shape)
            self.assertAlmostEqual(x.nbytes / q.nbytes, ratio, delta=0.2)    # bytes really shrink
            self.assertLessEqual(np.abs(x - y).max(), m["scale"] * 0.5 + 1e-6)
        q, m = k.compress_activations(np.full((3, 3), 2.5, np.float32), 4)
        np.testing.assert_allclose(k.decompress_activations(q, m), 2.5)


class TestCalibrationData(unittest.TestCase):
    """Uses the real measurements committed in calibration_rtx2050.json."""

    @classmethod
    def setUpClass(cls):
        cls.cal_mod = _load("calibrator")
        cls.cal = cls.cal_mod.Calibrator.load(str(GAC / "calibration_rtx2050.json"))
        cls.data = json.loads((GAC / "calibration_rtx2050.json").read_text())

    def test_measurements_say_cuda_dense_beats_cpu_sparse(self):
        t = {(r["operation"], r["substrate"], r["size"]): r["time_ms"] for r in self.data["results"]}
        for n in (256, 512, 1024, 2048):
            self.assertLess(t[("attention_dense", "cuda", n)], t[("attention_sparse", "cpu", n)], n)

    def test_thresholds_follow_measurements(self):
        th = self.cal.thresholds()
        self.assertEqual(th["gpu_matmul_threshold"], 128)
        self.assertIsNone(th["sparse_attention_threshold"])          # sparse never won on this GPU
        self.assertEqual(th["attention_default"], {"substrate": "cuda", "algorithm": "dense"})
        self.assertIsNone(th["strassen_threshold"])                  # never measured -> never used

    def test_route_off_grid_sizes_use_the_fast_path(self):
        # regression: the never-crossover rule used to return the SLOWER cpu/block_sparse path
        for n in (300, 1500, 3000, 100000):
            r = self.cal.route("attention", n)
            self.assertEqual((r["substrate"], r["algorithm"]), ("cuda", "dense"), n)
        self.assertEqual(self.cal.route("matmul", 700)["substrate"], "cuda")
        self.assertEqual(self.cal.route("matmul", 100)["substrate"], "cpu")

    def test_report_mentions_always(self):
        self.assertIn("ALWAYS cuda/dense", self.cal.report())


class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, str(ROOT / "resources"))
        from gac.planner import ACAPlanner, Substrate, SubstrateProfile
        cls.P, cls.S, cls.SP = ACAPlanner, Substrate, SubstrateProfile
        cls.cal_mod = _load("calibrator")

    def with_cuda(self, planner):
        planner.substrates["cuda"] = self.SP(name="fake", substrate=self.S.CUDA, cores=16, memory_gb=4.0)
        return planner

    def test_uncalibrated_defaults_are_exact_and_conservative(self):
        p = self.P()
        self.assertEqual(p.plan("matmul", 4096).algorithm, "blas")                 # never Strassen unprompted
        self.assertNotEqual(p.plan("attention_dense", 4096).algorithm, "block_sparse")
        self.assertNotEqual(p.plan("attention_dense", 4096, allow_approximate=True).algorithm, "block_sparse")

    def test_calibrated_gpu_machine_routes_to_cuda_dense(self):
        cal = self.cal_mod.Calibrator.load(str(GAC / "calibration_rtx2050.json"))
        p = self.with_cuda(self.P(cal))
        self.assertEqual(p.plan("attention_dense", 2048).substrate, self.S.CUDA)
        self.assertEqual(p.plan("attention_dense", 2048, allow_approximate=True).algorithm, "dense")
        self.assertEqual(p.plan("matmul", 1024).substrate, self.S.CUDA)

    def test_sparse_only_with_opt_in_and_measured_win(self):
        cal = self.cal_mod.Calibrator.load(str(GAC / "calibration_rtx2050.json"))
        cal.results = [r for r in cal.results if r.substrate == "cpu"]      # CPU-only machine
        cal.has_cuda = False
        cal.rules = {}
        cal._derive_rules()
        thr = cal.thresholds()["sparse_attention_threshold"]
        self.assertEqual(thr, 2048)                                         # CPU: sparse wins only at 2048
        p = self.P(cal)
        self.assertNotEqual(p.plan("attention_dense", 2048).algorithm, "block_sparse")
        self.assertEqual(p.plan("attention_dense", 2048, allow_approximate=True).algorithm, "block_sparse")
        self.assertNotEqual(p.plan("attention_dense", 1024, allow_approximate=True).algorithm, "block_sparse")


# --- NumPy transcription of the exact vectorised steps in runtime._attention_block_sparse ----------
def torch_style_sparse(Q, K, V, bs, top_k, causal):
    S, D = Q.shape
    nb = -(-S // bs); k_eff = min(top_k, nb); pad = nb * bs - S
    Qp, Kp, Vp = (np.pad(x, ((0, pad), (0, 0))) for x in (Q, K, V))
    Qb, Kb, Vb = (x.reshape(nb, bs, D) for x in (Qp, Kp, Vp))
    valid = (np.arange(nb * bs) < S).astype(Q.dtype).reshape(nb, bs, 1)
    cnt = np.maximum(valid.sum(1), 1)
    Qm, Km = (Qb * valid).sum(1) / cnt, (Kb * valid).sum(1) / cnt
    bsc = Qm @ Km.T / np.sqrt(D)
    bsc[np.eye(nb, dtype=bool)] = np.inf
    if causal:
        bsc[np.triu(np.ones((nb, nb), bool), 1)] = -np.inf
    top = np.argsort(-bsc, axis=-1)[:, :k_eff]
    pos = np.arange(bs)
    outs = []
    for qi in range(nb):
        idx = top[qi]
        selK = Kb[idx].reshape(k_eff * bs, D); selV = Vb[idx].reshape(k_eff * bs, D)
        key_pos = (idx[:, None] * bs + pos).reshape(-1)
        q_pos = qi * bs + pos
        sc = Qb[qi] @ selK.T / np.sqrt(D)
        invalid = key_pos[None, :] >= S
        if causal:
            invalid = invalid | (key_pos[None, :] > q_pos[:, None])
        sc = np.where(invalid, -np.inf, sc)
        sc = sc - sc.max(-1, keepdims=True)
        w = np.exp(sc); w /= w.sum(-1, keepdims=True)
        outs.append(w @ selV)
    return np.concatenate(outs, 0)[:S]


def chunked_causal_linear(Q, K, V, chunk):
    elu1 = lambda x: np.where(x > 0, x, np.exp(x) - 1) + 1
    Qf, Kf = elu1(Q), elu1(K)
    S, D = Q.shape
    state = np.zeros((D, V.shape[1])); z = np.zeros(D); outs = []
    for s0 in range(0, S, chunk):
        q, kk, v = Qf[s0:s0 + chunk], Kf[s0:s0 + chunk], V[s0:s0 + chunk]
        intra = np.tril(q @ kk.T)
        num = q @ state + intra @ v
        den = q @ z + intra.sum(-1)
        outs.append(num / (den[:, None] + 1e-6))
        state = state + kk.T @ v; z = z + kk.sum(0)
    return np.concatenate(outs, 0)


class TestRuntimeAlgorithmsViaNumpyTwin(unittest.TestCase):
    """The torch runtime cannot run in every environment; its algorithms are validated here."""

    def test_vectorised_sparse_matches_reference_kernel(self):
        rng = np.random.default_rng(1)
        for S in (96, 100, 130):                       # includes sizes that need padding
            Q, K, V = (rng.standard_normal((S, 16)) for _ in range(3))
            for causal in (False, True):
                a = torch_style_sparse(Q, K, V, 32, 3, causal)
                b = k.attention_block_sparse(Q, K, V, 32, 3, causal=causal)
                np.testing.assert_allclose(a, b, atol=1e-10, err_msg=f"S={S} causal={causal}")

    def test_padding_is_masked(self):
        rng = np.random.default_rng(2)
        Q, K, V = (rng.standard_normal((100, 8)) for _ in range(3))
        np.testing.assert_allclose(torch_style_sparse(Q, K, V, 32, 99, False), k.attention_dense(Q, K, V), atol=1e-10)

    def test_chunked_causal_linear_attention_is_exact(self):
        rng = np.random.default_rng(3)
        Q, K, V = (rng.standard_normal((130, 8)) for _ in range(3))
        elu1 = lambda x: np.where(x > 0, x, np.exp(x) - 1) + 1
        Qf, Kf = elu1(Q), elu1(K)
        A = np.tril(Qf @ Kf.T)
        ref = (A @ V) / (A.sum(-1, keepdims=True) + 1e-6)
        for chunk in (1, 7, 64, 200):
            np.testing.assert_allclose(chunked_causal_linear(Q, K, V, chunk), ref, atol=1e-9)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestRuntimeTorch(unittest.TestCase):
    def setUp(self):
        import sys, torch
        sys.path.insert(0, str(ROOT / "resources"))
        from gac.runtime import GaCRuntime
        self.torch, self.rt = torch, GaCRuntime()

    def qkv(self, B=2, H=3, S=100, D=16):
        g = self.torch.Generator().manual_seed(0)
        return [self.torch.randn(B, H, S, D, generator=g) for _ in range(3)]

    def test_all_exact_modes_agree(self):
        Q, K, V = self.qkv()
        for causal in (False, True):
            ref = self.rt.attention(Q, K, V, mode="dense", causal=causal)
            for mode in ("flash", "auto"):
                out = self.rt.attention(Q, K, V, mode=mode, causal=causal)
                self.assertTrue(self.torch.allclose(out, ref, atol=1e-5), (mode, causal))

    def test_sparse_matches_numpy_reference_and_is_exact_with_all_blocks(self):
        Q, K, V = self.qkv(B=1, H=1)
        for causal in (False, True):
            out = self.rt.attention(Q, K, V, mode="sparse", top_k_blocks=99, causal=causal)
            ref = self.rt.attention(Q, K, V, mode="dense", causal=causal)
            self.assertTrue(self.torch.allclose(out, ref, atol=1e-5))
            out = self.rt.attention(Q, K, V, mode="sparse", block_size=16, top_k_blocks=3, causal=causal)
            npref = k.attention_block_sparse(*(x[0, 0].numpy() for x in (Q, K, V)), 16, 3, causal=causal)
            np.testing.assert_allclose(out[0, 0].numpy(), npref, atol=1e-4)

    def test_non_contiguous_inputs(self):
        Q, K, V = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in self.qkv(S=70))
        self.assertFalse(Q.is_contiguous())
        self.rt.attention(Q, K, V, mode="sparse")                        # used to raise on .view()

    def test_causal_linear_attention_matches_numpy(self):
        Q, K, V = self.qkv(B=1, H=1, S=70, D=8)
        out = self.rt.linear_attention(Q, K, V, causal=True)
        ref = chunked_causal_linear(*(x[0, 0].double().numpy() for x in (Q, K, V)), 64)
        np.testing.assert_allclose(out[0, 0].double().numpy(), ref, atol=1e-4)

    def test_sparse_rejects_masks_instead_of_dropping_them(self):
        Q, K, V = self.qkv()
        with self.assertRaises(ValueError):
            self.rt.attention(Q, K, V, mask=self.torch.ones(100, 100), mode="sparse")

    def test_triton_import_name_exists(self):
        src = (GAC / "runtime.py").read_text()
        tri = (GAC / "kernels_triton.py").read_text()
        self.assertIn("triton_attention", tri)
        self.assertNotIn("import triton_matmul, triton_fused_attention", src)


class TestStaticWiring(unittest.TestCase):
    def test_runtime_imports_names_that_exist_in_triton_module(self):
        src = (GAC / "runtime.py").read_text()
        tri = (GAC / "kernels_triton.py").read_text()
        m = [l for l in src.splitlines() if "from .kernels_triton import" in l][0]
        for name in [n.strip() for n in m.split("import")[1].split(",")]:
            self.assertRegex(tri, rf"(def {name}\b|^{name}\s*=)", name)


if __name__ == "__main__":
    unittest.main()
