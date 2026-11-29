import unittest

import numpy as np

from prototype.quantum_features import (fidelity_kernel_closed_form, kernel_attention_reference,
                                        mps_fidelity_kernel)


class TestKernel(unittest.TestCase):
    def test_closed_form_matches_mps_overlap(self):
        rng = np.random.default_rng(0)
        A, B = rng.uniform(-3, 3, (5, 4)), rng.uniform(-3, 3, (6, 4))
        np.testing.assert_allclose(fidelity_kernel_closed_form(A, B), mps_fidelity_kernel(A, B), atol=1e-10)

    def test_kernel_properties(self):
        rng = np.random.default_rng(1)
        A = rng.uniform(-3, 3, (7, 3))
        K = fidelity_kernel_closed_form(A, A)
        np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12)
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        self.assertTrue((K >= 0).all() and (K <= 1 + 1e-12).all())
        self.assertGreater(np.linalg.eigvalsh(K).min(), -1e-10)      # positive semi-definite

    def test_entangling_encoding_is_a_valid_kernel_and_differs(self):
        rng = np.random.default_rng(2)
        A = rng.uniform(-3, 3, (4, 4))
        Kp = mps_fidelity_kernel(A, A, entangle=False)
        Ke = mps_fidelity_kernel(A, A, entangle=True)
        np.testing.assert_allclose(np.diag(Ke), 1.0, atol=1e-9)
        self.assertGreater(np.abs(Kp - Ke).max(), 1e-3)             # entanglement changes the kernel

    def test_reference_attention_is_causal_and_normalised(self):
        rng = np.random.default_rng(3)
        S, D, H, Q = 6, 8, 2, 3
        W = [rng.normal(size=s) * 0.5 for s in ((D, H * Q), (D, H * Q), (D, D), (D, D))]
        x = rng.normal(size=(S, D))
        y1 = kernel_attention_reference(x, *W, n_heads=H, n_qubits=Q)
        x2 = x.copy(); x2[-1] += 5.0
        y2 = kernel_attention_reference(x2, *W, n_heads=H, n_qubits=Q)
        np.testing.assert_allclose(y1[:-1], y2[:-1], atol=1e-12)


@unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "torch not installed")
class TestTorchTwin(unittest.TestCase):
    def test_torch_matches_numpy_reference(self):
        import torch
        from prototype.sovereign_transformer import QuantumKernelAttention
        torch.manual_seed(0)
        S, D, H, Q = 6, 8, 2, 3
        m = QuantumKernelAttention(D, H, Q, causal=True).double()
        for lin in (m.q_proj, m.k_proj, m.v_proj, m.o_proj):
            torch.nn.init.zeros_(lin.bias)
        x = torch.randn(1, S, D, dtype=torch.double)
        ref = kernel_attention_reference(
            x[0].numpy(), m.q_proj.weight.detach().numpy().T, m.k_proj.weight.detach().numpy().T,
            m.v_proj.weight.detach().numpy().T, m.o_proj.weight.detach().numpy().T, H, Q)
        np.testing.assert_allclose(m(x)[0].detach().numpy(), ref, atol=1e-9)

    def test_block_runs_and_backprops(self):
        import torch
        from prototype.sovereign_transformer import HyperspaceTransformerBlock
        b = HyperspaceTransformerBlock(32, 4, 3)
        x = torch.randn(2, 5, 32, requires_grad=True)
        b(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
