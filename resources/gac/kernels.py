"""
GPU as Code — Kernel Primitives
Algorithmic Compute Abstraction (ACA) Layer

These are software implementations of GPU-class operations,
optimized through algorithmic sophistication rather than hardware parallelism.
"""

import numpy as np
import time
from typing import Optional, Tuple


def matmul_naive(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Naive O(n³) matrix multiply. Baseline for comparison."""
    n, m = A.shape
    m2, p = B.shape
    assert m == m2
    C = np.zeros((n, p), dtype=A.dtype)
    for i in range(n):
        for j in range(p):
            for k in range(m):
                C[i, j] += A[i, k] * B[k, j]
    return C


def matmul_tiled(A: np.ndarray, B: np.ndarray, tile_size: int = 64) -> np.ndarray:
    """
    Cache-tiled matrix multiplication.
    
    GPU equivalent: Shared memory tiling in CUDA.
    Software strategy: Partition matrices into tiles that fit in L1/L2 cache,
    reducing DRAM accesses from O(n³) to O(n³/T) where T = tile_size.
    
    This is the fundamental GaC insight: the GPU's shared memory is just
    a software-managed cache. We can achieve the same effect with cache-aware
    blocking on CPU.
    """
    n, m = A.shape
    m2, p = B.shape
    assert m == m2
    C = np.zeros((n, p), dtype=A.dtype)
    
    for i0 in range(0, n, tile_size):
        for j0 in range(0, p, tile_size):
            for k0 in range(0, m, tile_size):
                # Tile boundaries
                i1 = min(i0 + tile_size, n)
                j1 = min(j0 + tile_size, p)
                k1 = min(k0 + tile_size, m)
                
                # This inner block fits in cache — equivalent to GPU shared memory
                C[i0:i1, j0:j1] += A[i0:i1, k0:k1] @ B[k0:k1, j0:j1]
    
    return C


def matmul_strassen(A: np.ndarray, B: np.ndarray, threshold: int = 64) -> np.ndarray:
    """
    Strassen's algorithm: O(n^2.807) multiplications, via 7 recursive products.

    Exact for any (n,m)@(m,p) shapes (inputs are zero-padded to a square).
    Honest performance note: with a BLAS base case, Strassen only wins once n
    is far above the sizes where BLAS is already saturating the CPU, and it is
    numerically less accurate than a plain product. Measure it with
    benchmark_matmul() on YOUR machine before routing to it; on the machines
    this repo was measured on, plain BLAS was faster at every size tested.
    """
    n, m = A.shape
    m2, p = B.shape
    if m != m2:
        raise ValueError(f"shape mismatch: {A.shape} @ {B.shape}")
    N = max(n, m, p)
    if (n, m, p) != (N, N, N):
        Ap = np.zeros((N, N), dtype=A.dtype); Ap[:n, :m] = A
        Bp = np.zeros((N, N), dtype=B.dtype); Bp[:m, :p] = B
        return _strassen_square(Ap, Bp, threshold)[:n, :p]
    return _strassen_square(A, B, threshold)


def _strassen_square(A: np.ndarray, B: np.ndarray, threshold: int) -> np.ndarray:
    n = A.shape[0]
    if n <= threshold:
        return A @ B
    if n % 2 != 0:
        Ap = np.zeros((n + 1, n + 1), dtype=A.dtype); Ap[:n, :n] = A
        Bp = np.zeros((n + 1, n + 1), dtype=B.dtype); Bp[:n, :n] = B
        return _strassen_square(Ap, Bp, threshold)[:n, :n]
    mid = n // 2
    A11, A12, A21, A22 = A[:mid, :mid], A[:mid, mid:], A[mid:, :mid], A[mid:, mid:]
    B11, B12, B21, B22 = B[:mid, :mid], B[:mid, mid:], B[mid:, :mid], B[mid:, mid:]
    M1 = _strassen_square(A11 + A22, B11 + B22, threshold)
    M2 = _strassen_square(A21 + A22, B11, threshold)
    M3 = _strassen_square(A11, B12 - B22, threshold)
    M4 = _strassen_square(A22, B21 - B11, threshold)
    M5 = _strassen_square(A11 + A12, B22, threshold)
    M6 = _strassen_square(A21 - A11, B11 + B12, threshold)
    M7 = _strassen_square(A12 - A22, B21 + B22, threshold)
    C = np.empty_like(A)
    C[:mid, :mid] = M1 + M4 - M5 + M7
    C[:mid, mid:] = M3 + M5
    C[mid:, :mid] = M2 + M4
    C[mid:, mid:] = M1 - M2 + M3 + M6
    return C


def softmax_stable(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax (max-subtraction). Three passes, materialises exp(x)."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# Historical name kept for compatibility. It is NOT fused or online; see softmax_online.
softmax_fused = softmax_stable


def softmax_online(x: np.ndarray, block: int = 256) -> np.ndarray:
    """
    Genuine online softmax over the last axis (Milakov & Gimelshein 2018):
    one streaming pass maintains the running max m and normaliser d,
        d <- d * exp(m_old - m_new) + sum(exp(x_blk - m_new)),
    without ever holding exp() of the whole row. A second pass writes the output.
    Equal to softmax_stable up to float rounding (tested).
    """
    x = np.asarray(x)
    n = x.shape[-1]
    m = np.full(x.shape[:-1] + (1,), -np.inf, dtype=x.dtype)
    d = np.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
    for s in range(0, n, block):
        blk = x[..., s:s + block]
        m_new = np.maximum(m, blk.max(axis=-1, keepdims=True))
        d = d * np.exp(m - m_new) + np.exp(blk - m_new).sum(axis=-1, keepdims=True)
        m = m_new
    out = np.empty_like(x)
    for s in range(0, n, block):
        out[..., s:s + block] = np.exp(x[..., s:s + block] - m) / d
    return out


def attention_dense(Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False) -> np.ndarray:
    """Exact reference attention (single head, (seq, d))."""
    seq, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    if causal:
        scores = np.where(np.tril(np.ones((seq, seq), dtype=bool)), scores, -np.inf)
    return softmax_stable(scores) @ V


def attention_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """Relative L2 error ||approx - exact|| / ||exact||."""
    return float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-30))


def attention_block_sparse(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray,
    block_size: int = 32,
    top_k_blocks: int = 4,
    causal: bool = False,
    include_diagonal: bool = True,
) -> np.ndarray:
    """
    Block-sparse attention: each query block attends to `top_k_blocks` key blocks
    chosen by a cheap proxy (dot product of block means). Cost O(n * k * block).

    This is an APPROXIMATION of dense attention, not an equivalent algorithm.
    How good it is depends on the data; measure it with attention_error().
    Always including the query block's own (diagonal) block is what makes it
    usable for language-like locality; with `causal=True` keys after the query
    are masked exactly and the diagonal block is mandatory.
    The result equals dense attention exactly when top_k_blocks >= number of blocks.
    """
    seq_len, d = Q.shape
    n_blocks = (seq_len + block_size - 1) // block_size
    if causal:
        include_diagonal = True
    bounds = [(i * block_size, min((i + 1) * block_size, seq_len)) for i in range(n_blocks)]
    Q_means = np.stack([Q[a:b].mean(axis=0) for a, b in bounds])
    K_means = np.stack([K[a:b].mean(axis=0) for a, b in bounds])
    block_scores = Q_means @ K_means.T / np.sqrt(d)
    if causal:
        block_scores = np.where(np.tril(np.ones((n_blocks, n_blocks), dtype=bool)), block_scores, -np.inf)
    k_eff = min(top_k_blocks, n_blocks)

    output = np.zeros_like(Q)
    for qi, (qa, qb) in enumerate(bounds):
        sc = block_scores[qi].copy()
        chosen = []
        if include_diagonal:
            chosen.append(qi)
            sc[qi] = -np.inf
        order = np.argsort(sc)[::-1]
        for j in order:
            if len(chosen) >= k_eff or not np.isfinite(sc[j]):
                break
            chosen.append(int(j))
        chosen.sort()
        key_idx = np.concatenate([np.arange(*bounds[j]) for j in chosen])
        scores = Q[qa:qb] @ K[key_idx].T / np.sqrt(d)
        if causal:
            scores = np.where(key_idx[None, :] <= np.arange(qa, qb)[:, None], scores, -np.inf)
        output[qa:qb] = softmax_stable(scores) @ V[key_idx]
    return output


_PACKABLE = (1, 2, 4)


def compress_activations(x: np.ndarray, bits: int = 8) -> Tuple[np.ndarray, dict]:
    """
    Uniform asymmetric quantisation to `bits` bits with REAL bit packing for
    1/2/4 bits (so the byte count really shrinks). 8 bits -> uint8, 9-16 -> uint16.
    Note: this is storage compression, not FP16/BF16 mixed precision.
    """
    if not (1 <= bits <= 16):
        raise ValueError("bits must be in 1..16")
    x = np.asarray(x)
    x_min, x_max = float(x.min()), float(x.max())
    qmax = (1 << bits) - 1
    meta = {"bits": bits, "shape": x.shape, "dtype": x.dtype, "n": x.size, "const": None}
    if x_max == x_min:
        meta.update(scale=1.0, zero_point=0, const=x_min)
        q = np.zeros(x.size, dtype=np.uint8 if bits <= 8 else np.uint16)
    else:
        scale = (x_max - x_min) / qmax
        zero_point = int(np.clip(round(-x_min / scale), 0, qmax))
        q = np.clip(np.round(x.ravel() / scale + zero_point), 0, qmax).astype(np.uint8 if bits <= 8 else np.uint16)
        meta.update(scale=scale, zero_point=zero_point)
    if bits in _PACKABLE:
        per = 8 // bits
        pad = (-q.size) % per
        qp = np.concatenate([q, np.zeros(pad, dtype=q.dtype)]).reshape(-1, per)
        packed = np.zeros(qp.shape[0], dtype=np.uint8)
        for k in range(per):
            packed |= (qp[:, k] << (bits * k)).astype(np.uint8)
        meta["packed"] = True
        return packed, meta
    meta["packed"] = False
    return q, meta


def decompress_activations(x_quant: np.ndarray, meta: dict) -> np.ndarray:
    """Dequantise to float32 with the original shape."""
    bits = meta["bits"]
    if meta["const"] is not None:
        return np.full(meta["shape"], meta["const"], dtype=np.float32)
    if meta.get("packed"):
        per = 8 // bits
        mask = (1 << bits) - 1
        q = np.stack([(x_quant >> (bits * k)) & mask for k in range(per)], axis=1).reshape(-1)[: meta["n"]]
    else:
        q = x_quant
    return ((q.astype(np.float32) - meta["zero_point"]) * meta["scale"]).reshape(meta["shape"])


# ============================================================
# Benchmarks
# ============================================================

def benchmark_matmul(sizes=[64, 128, 256, 512, 1024]):
    """Compare matmul implementations across sizes."""
    print("=" * 70)
    print("GPU as Code — Matrix Multiplication Benchmark")
    print("=" * 70)
    print(f"{'Size':>6} | {'NumPy(BLAS)':>12} | {'Tiled':>12} | {'Strassen':>12} | {'Tiled/BLAS':>10}")
    print("-" * 70)
    
    for n in sizes:
        A = np.random.randn(n, n).astype(np.float32)
        B = np.random.randn(n, n).astype(np.float32)
        
        # NumPy (BLAS baseline — this IS the GPU-equivalent optimized path)
        t0 = time.perf_counter()
        C_blas = A @ B
        t_blas = time.perf_counter() - t0
        
        # Cache-tiled
        t0 = time.perf_counter()
        C_tiled = matmul_tiled(A, B, tile_size=64)
        t_tiled = time.perf_counter() - t0
        
        # Strassen
        t0 = time.perf_counter()
        C_strassen = matmul_strassen(A, B, threshold=64)
        t_strassen = time.perf_counter() - t0
        
        # Verify correctness
        err_tiled = np.max(np.abs(C_blas - C_tiled))
        err_strassen = np.max(np.abs(C_blas - C_strassen))
        
        ratio = t_tiled / t_blas if t_blas > 0 else float('inf')
        
        print(f"{n:>6} | {t_blas*1000:>10.2f}ms | {t_tiled*1000:>10.2f}ms | {t_strassen*1000:>10.2f}ms | {ratio:>10.1f}x")
    
    print()


def _structured_qkv(seq_len, d, rng):
    """Locality-structured Q/K (nearby tokens similar) -- closer to real attention than i.i.d. noise."""
    pos = np.arange(seq_len)[:, None]
    freqs = np.array([1.0, 2.0, 4.0, 8.0])[None, :] * 2 * np.pi / 256.0
    feat = np.concatenate([np.sin(pos * freqs), np.cos(pos * freqs)], axis=1) * 3.0
    proj = rng.standard_normal((feat.shape[1], d)).astype(np.float32)
    Q = feat @ proj + 0.3 * rng.standard_normal((seq_len, d)).astype(np.float32)
    K = feat @ proj + 0.3 * rng.standard_normal((seq_len, d)).astype(np.float32)
    V = rng.standard_normal((seq_len, d)).astype(np.float32)
    return Q.astype(np.float32), K.astype(np.float32), V


def benchmark_attention(seq_lengths=(128, 256, 512, 1024, 2048), repeats=3):
    """Dense vs block-sparse: time AND error, on random and locality-structured data."""
    d = 64
    rng = np.random.default_rng(0)
    print("=" * 86)
    print("GPU as Code - Attention benchmark (dense vs block-sparse, block=32, k=4, with diagonal)")
    print("=" * 86)
    print(f"{'SeqLen':>7} | {'Dense':>10} | {'Sparse':>10} | {'Speedup':>8} | {'RelErr random':>13} | {'RelErr local':>12}")
    print("-" * 86)
    for n in seq_lengths:
        Q, K, V = (rng.standard_normal((n, d)).astype(np.float32) for _ in range(3))

        def best(fn):
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
            return min(ts), out

        t_dense, out_d = best(lambda: attention_dense(Q, K, V))
        t_sparse, out_s = best(lambda: attention_block_sparse(Q, K, V, 32, 4))
        Qs, Ks, Vs = _structured_qkv(n, d, rng)
        err_local = attention_error(attention_block_sparse(Qs, Ks, Vs, 32, 4), attention_dense(Qs, Ks, Vs))
        print(f"{n:>7} | {t_dense * 1e3:>8.2f}ms | {t_sparse * 1e3:>8.2f}ms | {t_dense / t_sparse:>6.2f}x |"
              f" {attention_error(out_s, out_d):>13.3f} | {err_local:>12.3f}")
    print("Speedup is only meaningful together with the error columns: sparse attention is an approximation.\n")


def benchmark_compression():
    """Demonstrate compression as computational acceleration."""
    print("=" * 70)
    print("GPU as Code — Compression as Acceleration")
    print("=" * 70)
    
    # Simulate a typical activation tensor
    x = np.random.randn(1024, 768).astype(np.float32)
    
    for bits in [8, 4, 2]:
        x_q, meta = compress_activations(x, bits=bits)
        x_deq = decompress_activations(x_q, meta)
        
        orig_bytes = x.nbytes
        comp_bytes = x_q.nbytes
        ratio = orig_bytes / comp_bytes
        mse = np.mean((x - x_deq) ** 2)
        max_err = np.max(np.abs(x - x_deq))
        
        print(f"  {bits}-bit: {orig_bytes/1024:.0f}KB → {comp_bytes/1024:.0f}KB "
              f"({ratio:.1f}x compression) | MSE: {mse:.6f} | MaxErr: {max_err:.4f}")
    
    print()


if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  GPU as Code — Algorithmic Compute Abstraction (ACA)           ║")
    print("║  Artifact Virtual | Ghost Protocol Paper #1                     ║")
    print("║  'A GPU is code. And code has no ceiling.'                      ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    
    benchmark_matmul(sizes=[64, 128, 256, 512])
    benchmark_attention(seq_lengths=[128, 256, 512, 1024])
    benchmark_compression()
    
    print("All benchmarks complete.")
    print("Next: PyTorch CUDA kernels on Victus RTX 2050")
