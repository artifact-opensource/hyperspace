"""
GPU as Code — PyTorch CUDA Kernels
Target: Victus RTX 2050 (4GB VRAM, compute cap 8.6)

These implement the same ACA primitives as kernels.py but using PyTorch
with optional CUDA acceleration. The thesis: the ALGORITHM is the same
whether it runs on CPU or GPU. The GPU just makes the data-parallel
parts faster — but the algorithmic advantage (complexity reduction,
sparsity, compression) is substrate-independent.
"""

import torch
import torch.nn.functional as F
import time
from typing import Optional, Tuple


def detect_substrate():
    """Detect available compute substrates."""
    substrates = {'cpu': True}
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        substrates['cuda'] = {
            'name': gpu.name,
            'vram_gb': gpu.total_memory / 1e9,
            'compute_cap': f'{gpu.major}.{gpu.minor}',
            'cores': gpu.multi_processor_count,
        }
    return substrates


def matmul_tiled_torch(A: torch.Tensor, B: torch.Tensor, tile_size: int = 128) -> torch.Tensor:
    """
    Cache-tiled matmul in PyTorch.
    On CUDA: tiles map to GPU thread blocks (shared memory).
    On CPU: tiles map to L1/L2 cache lines.
    Same algorithm, different substrate.
    """
    n, m = A.shape
    _, p = B.shape
    C = torch.zeros(n, p, device=A.device, dtype=A.dtype)
    
    for i0 in range(0, n, tile_size):
        for j0 in range(0, p, tile_size):
            for k0 in range(0, m, tile_size):
                i1 = min(i0 + tile_size, n)
                j1 = min(j0 + tile_size, p)
                k1 = min(k0 + tile_size, m)
                C[i0:i1, j0:j1] += A[i0:i1, k0:k1] @ B[k0:k1, j0:j1]
    
    return C


def attention_flash_style(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
    block_size: int = 64
) -> torch.Tensor:
    """
    FlashAttention-style tiled attention.
    
    The key insight: FlashAttention was an ALGORITHMIC innovation, not a 
    hardware one. It tiles the attention computation to avoid materializing
    the full N×N attention matrix. This works on ANY substrate.
    
    Memory: O(N) instead of O(N²)
    Compute: O(N²) same as dense, but with much better memory access pattern
    """
    seq_len, d = Q.shape
    scale = d ** -0.5
    
    output = torch.zeros_like(Q)
    row_max = torch.full((seq_len,), float('-inf'), device=Q.device)
    row_sum = torch.zeros(seq_len, device=Q.device)
    
    n_blocks = (seq_len + block_size - 1) // block_size
    
    for j in range(n_blocks):
        j_start = j * block_size
        j_end = min(j_start + block_size, seq_len)
        
        K_block = K[j_start:j_end]  # (bs, d)
        V_block = V[j_start:j_end]  # (bs, d)
        
        # Compute scores for this K block against all queries
        scores = Q @ K_block.T * scale  # (seq_len, bs)
        
        # Online softmax update (FlashAttention algorithm)
        block_max = scores.max(dim=-1).values  # (seq_len,)
        new_max = torch.maximum(row_max, block_max)
        
        # Rescale previous accumulator
        exp_diff = torch.exp(row_max - new_max)
        row_sum = row_sum * exp_diff
        output = output * exp_diff.unsqueeze(-1)
        
        # Add current block contribution
        exp_scores = torch.exp(scores - new_max.unsqueeze(-1))  # (seq_len, bs)
        row_sum = row_sum + exp_scores.sum(dim=-1)
        output = output + exp_scores @ V_block
        
        row_max = new_max
    
    # Final normalization
    output = output / row_sum.unsqueeze(-1)
    return output


def attention_block_sparse_torch(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
    block_size: int = 32,
    top_k_blocks: int = 4
) -> torch.Tensor:
    """
    Block-sparse attention in PyTorch.
    Only computes attention for the top-k most relevant blocks per query block.
    
    Complexity: O(n * k * block_size²) vs O(n²) for dense.
    At seq_len=2048 with k=4, bs=32: ~16x less computation than dense.
    """
    seq_len, d = Q.shape
    scale = d ** -0.5
    n_blocks = (seq_len + block_size - 1) // block_size
    
    # Block means for cheap routing
    Q_blocks = [Q[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
    K_blocks = [K[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
    V_blocks = [V[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
    
    Q_means = torch.stack([b.mean(dim=0) for b in Q_blocks])
    K_means = torch.stack([b.mean(dim=0) for b in K_blocks])
    
    # Block-level routing scores
    block_scores = Q_means @ K_means.T * scale
    top_k = min(top_k_blocks, n_blocks)
    _, top_indices = block_scores.topk(top_k, dim=-1)
    
    output = torch.zeros_like(Q)
    
    for qi in range(n_blocks):
        q_start = qi * block_size
        q_end = min(q_start + block_size, seq_len)
        q_block = Q[q_start:q_end]
        
        # Gather selected blocks
        sel_K = torch.cat([K_blocks[ki] for ki in top_indices[qi]], dim=0)
        sel_V = torch.cat([V_blocks[ki] for ki in top_indices[qi]], dim=0)
        
        scores = q_block @ sel_K.T * scale
        attn = F.softmax(scores, dim=-1)
        output[q_start:q_end] = attn @ sel_V
    
    return output


def quantize_dynamic(x: torch.Tensor, bits: int = 8) -> Tuple[torch.Tensor, dict]:
    """
    Dynamic range quantization.
    Reduces memory footprint and bandwidth requirements.
    """
    x_min, x_max = x.min(), x.max()
    qmax = (1 << bits) - 1
    scale = (x_max - x_min) / qmax if x_max != x_min else torch.tensor(1.0)
    zero_point = torch.round(-x_min / scale).int()
    
    x_q = torch.clamp(torch.round(x / scale + zero_point.float()), 0, qmax).to(torch.uint8)
    meta = {'scale': scale, 'zero_point': zero_point, 'bits': bits}
    return x_q, meta


def dequantize(x_q: torch.Tensor, meta: dict) -> torch.Tensor:
    return (x_q.float() - meta['zero_point'].float()) * meta['scale']


# ============================================================
# Cross-Substrate Benchmarks
# ============================================================

def benchmark_cross_substrate():
    """
    The ultimate GaC test: same algorithm, different substrates.
    Shows that algorithmic advantage is substrate-independent.
    """
    substrates = detect_substrate()
    print("\n" + "=" * 75)
    print("GPU as Code — Cross-Substrate Benchmark")
    print("=" * 75)
    print(f"\nDetected substrates: {list(substrates.keys())}")
    if 'cuda' in substrates:
        info = substrates['cuda']
        print(f"  GPU: {info['name']} ({info['vram_gb']:.1f}GB VRAM, compute {info['compute_cap']})")
    
    devices = ['cpu']
    if 'cuda' in substrates:
        devices.append('cuda')
    
    print(f"\n{'Operation':<30} | ", end="")
    for dev in devices:
        print(f"{dev:>12} | ", end="")
    if len(devices) > 1:
        print(f"{'Speedup':>8}", end="")
    print()
    print("-" * 75)
    
    test_cases = [
        ("MatMul 512x512", lambda dev: _bench_matmul(512, dev)),
        ("MatMul 1024x1024", lambda dev: _bench_matmul(1024, dev)),
        ("Dense Attn 512", lambda dev: _bench_dense_attn(512, dev)),
        ("Dense Attn 1024", lambda dev: _bench_dense_attn(1024, dev)),
        ("Flash Attn 512", lambda dev: _bench_flash_attn(512, dev)),
        ("Flash Attn 1024", lambda dev: _bench_flash_attn(1024, dev)),
        ("Sparse Attn 512 (k=4)", lambda dev: _bench_sparse_attn(512, dev)),
        ("Sparse Attn 1024 (k=4)", lambda dev: _bench_sparse_attn(1024, dev)),
    ]
    
    for name, bench_fn in test_cases:
        times = {}
        for dev in devices:
            times[dev] = bench_fn(dev)
        
        print(f"{name:<30} | ", end="")
        for dev in devices:
            print(f"{times[dev]*1000:>10.2f}ms | ", end="")
        if len(devices) > 1:
            speedup = times['cpu'] / times['cuda'] if times['cuda'] > 0 else 0
            print(f"{speedup:>6.2f}x", end="")
        print()


def _bench_matmul(n, device, warmup=3, runs=10):
    A = torch.randn(n, n, device=device)
    B = torch.randn(n, n, device=device)
    for _ in range(warmup):
        _ = A @ B
    if device == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = A @ B
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs


def _bench_dense_attn(seq_len, device, d=64, warmup=3, runs=10):
    Q = torch.randn(seq_len, d, device=device)
    K = torch.randn(seq_len, d, device=device)
    V = torch.randn(seq_len, d, device=device)
    scale = d ** -0.5
    
    for _ in range(warmup):
        _ = F.softmax(Q @ K.T * scale, dim=-1) @ V
    if device == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = F.softmax(Q @ K.T * scale, dim=-1) @ V
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs


def _bench_flash_attn(seq_len, device, d=64, warmup=3, runs=10):
    Q = torch.randn(seq_len, d, device=device)
    K = torch.randn(seq_len, d, device=device)
    V = torch.randn(seq_len, d, device=device)
    
    for _ in range(warmup):
        _ = attention_flash_style(Q, K, V)
    if device == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = attention_flash_style(Q, K, V)
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs


def _bench_sparse_attn(seq_len, device, d=64, warmup=3, runs=10):
    Q = torch.randn(seq_len, d, device=device)
    K = torch.randn(seq_len, d, device=device)
    V = torch.randn(seq_len, d, device=device)
    
    for _ in range(warmup):
        _ = attention_block_sparse_torch(Q, K, V, top_k_blocks=4)
    if device == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = attention_block_sparse_torch(Q, K, V, top_k_blocks=4)
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs


if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  GPU as Code — PyTorch Cross-Substrate Benchmarks              ║")
    print("║  Target: Victus RTX 2050 (4GB VRAM, compute 8.6)              ║")
    print("║  Thesis: The algorithm IS the GPU                              ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    benchmark_cross_substrate()
    
    print("\n✅ All benchmarks complete.")
    print("The algorithm doesn't change. The substrate does. That's GaC.")
