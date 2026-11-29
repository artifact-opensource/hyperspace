"""
GPU as Code — Custom CUDA Kernels via Triton
Target: Victus RTX 2050 (compute cap 8.6, Ampere)

These are actual GPU kernels written in Triton (Python → PTX → CUDA).
The thesis isn't that GPUs are useless — it's that the ALGORITHM is what
matters. These kernels demonstrate that when you DO have a GPU, algorithmic
sophistication still dominates.

Requires: torch, triton (pip install triton)
"""

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

import torch
import time


if HAS_TRITON:
    
    @triton.jit
    def matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        """
        Tiled matrix multiplication kernel.
        
        This is the software equivalent of a CUDA shared-memory matmul.
        Triton compiles this to PTX that runs on the GPU — but the ALGORITHM
        (tiling, blocking, accumulation) is identical to our CPU version in kernels.py.
        
        The GPU doesn't add intelligence. It adds throughput.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        
        # Compute block offsets
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        
        # Pointers to first block of A and B
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        
        # Accumulator
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        
        # Iterate over K dimension in blocks
        for k in range(0, K, BLOCK_SIZE_K):
            # Load blocks with boundary checks
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] + k < K), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] + k < K) & (offs_n[None, :] < N), other=0.0)
            
            # Block matmul — this is the SAME operation as our CPU tiled version
            acc += tl.dot(a, b)
            
            # Advance pointers
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk
        
        # Store result
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=mask)
    
    
    @triton.jit
    def fused_attention_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr,
        seq_len, d_model,
        stride_q, stride_k, stride_v, stride_o,
        BLOCK_SIZE: tl.constexpr,
        D_MODEL: tl.constexpr,
    ):
        """
        Fused attention kernel — computes Q @ K^T, softmax, @ V in one pass.
        
        This is FlashAttention's core idea expressed as a Triton kernel.
        The algorithm is IDENTICAL to attention_flash_style in kernels_torch.py.
        Different substrate (GPU vs CPU), same algorithm.
        """
        pid = tl.program_id(0)
        
        # This block handles one row of the attention matrix
        q_idx = pid
        if q_idx >= seq_len:
            return
        
        # Load this query vector
        q_offs = tl.arange(0, D_MODEL)
        q = tl.load(Q_ptr + q_idx * stride_q + q_offs, mask=q_offs < d_model)
        
        # Online softmax accumulators
        m_prev = float('-inf')
        l_prev = 0.0
        o_acc = tl.zeros((D_MODEL,), dtype=tl.float32)
        
        # Process K/V blocks
        for block_start in range(0, seq_len, BLOCK_SIZE):
            k_offs = block_start + tl.arange(0, BLOCK_SIZE)
            k_mask = k_offs < seq_len
            
            # Load K block
            k_block = tl.load(
                K_ptr + k_offs[:, None] * stride_k + q_offs[None, :],
                mask=k_mask[:, None] & (q_offs[None, :] < d_model),
                other=0.0
            )
            
            # Compute attention scores for this block
            scores = tl.sum(q[None, :] * k_block, axis=1)  # (BLOCK_SIZE,)
            scores = tl.where(k_mask, scores, float('-inf'))
            scale = 1.0 / tl.sqrt(tl.cast(d_model, tl.float32))
            scores = scores * scale
            
            # Online softmax update
            m_new = tl.maximum(m_prev, tl.max(scores, axis=0))
            
            # Rescale previous accumulator
            alpha = tl.exp(m_prev - m_new)
            l_prev = l_prev * alpha
            o_acc = o_acc * alpha
            
            # Add current block
            p = tl.exp(scores - m_new)
            l_prev += tl.sum(p, axis=0)
            
            # Load V block and accumulate
            v_block = tl.load(
                V_ptr + k_offs[:, None] * stride_v + q_offs[None, :],
                mask=k_mask[:, None] & (q_offs[None, :] < d_model),
                other=0.0
            )
            o_acc += tl.sum(p[:, None] * v_block, axis=0)
            
            m_prev = m_new
        
        # Final normalization
        o_acc = o_acc / l_prev
        
        # Store output
        tl.store(O_ptr + q_idx * stride_o + q_offs, o_acc, mask=q_offs < d_model)


def triton_matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Wrapper for Triton matmul kernel."""
    assert HAS_TRITON, "Triton not installed"
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
    )
    return C


def triton_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Wrapper for Triton fused attention kernel."""
    assert HAS_TRITON, "Triton not installed"
    seq_len, d = Q.shape
    O = torch.empty_like(Q)
    
    BLOCK_SIZE = 64
    # Pad d to power of 2 for Triton constexpr
    D_MODEL = triton.next_power_of_2(d)
    
    fused_attention_kernel[(seq_len,)](
        Q, K, V, O,
        seq_len, d,
        Q.stride(0), K.stride(0), V.stride(0), O.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        D_MODEL=D_MODEL,
    )
    return O


def benchmark_triton():
    """Benchmark Triton kernels vs PyTorch native."""
    if not HAS_TRITON:
        print("Triton not available. Install with: pip install triton")
        return
    
    if not torch.cuda.is_available():
        print("CUDA not available. Run on Victus RTX 2050.")
        return
    
    device = 'cuda'
    print("\n" + "=" * 70)
    print(f"GPU as Code — Triton Kernel Benchmarks")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("=" * 70)
    
    # MatMul benchmark
    print(f"\n{'Operation':<25} | {'PyTorch':>12} | {'Triton':>12} | {'Speedup':>8}")
    print("-" * 65)
    
    for n in [256, 512, 1024, 2048]:
        A = torch.randn(n, n, device=device)
        B = torch.randn(n, n, device=device)
        
        # Warmup
        for _ in range(5):
            _ = A @ B
            _ = triton_matmul(A, B)
        torch.cuda.synchronize()
        
        # PyTorch native
        t0 = time.perf_counter()
        for _ in range(20):
            _ = A @ B
        torch.cuda.synchronize()
        t_pytorch = (time.perf_counter() - t0) / 20
        
        # Triton
        t0 = time.perf_counter()
        for _ in range(20):
            _ = triton_matmul(A, B)
        torch.cuda.synchronize()
        t_triton = (time.perf_counter() - t0) / 20
        
        speedup = t_pytorch / t_triton if t_triton > 0 else 0
        print(f"MatMul {n}x{n:<17} | {t_pytorch*1000:>10.2f}ms | {t_triton*1000:>10.2f}ms | {speedup:>6.2f}x")
    
    # Attention benchmark
    print()
    d = 64
    for seq_len in [256, 512, 1024]:
        Q = torch.randn(seq_len, d, device=device)
        K = torch.randn(seq_len, d, device=device)
        V = torch.randn(seq_len, d, device=device)
        
        scale = d ** -0.5
        
        # Warmup
        for _ in range(5):
            _ = torch.nn.functional.softmax(Q @ K.T * scale, dim=-1) @ V
            _ = triton_attention(Q, K, V)
        torch.cuda.synchronize()
        
        # PyTorch
        t0 = time.perf_counter()
        for _ in range(20):
            _ = torch.nn.functional.softmax(Q @ K.T * scale, dim=-1) @ V
        torch.cuda.synchronize()
        t_pytorch = (time.perf_counter() - t0) / 20
        
        # Triton fused
        t0 = time.perf_counter()
        for _ in range(20):
            _ = triton_attention(Q, K, V)
        torch.cuda.synchronize()
        t_triton = (time.perf_counter() - t0) / 20
        
        speedup = t_pytorch / t_triton if t_triton > 0 else 0
        print(f"Fused Attn seq={seq_len:<14} | {t_pytorch*1000:>10.2f}ms | {t_triton*1000:>10.2f}ms | {speedup:>6.2f}x")
    
    print("\nThe algorithm is the GPU. The hardware is just throughput.")


if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  GPU as Code — Custom CUDA Kernels (Triton)                    ║")
    print("║  'A GPU is code. And code has no ceiling.'                     ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    benchmark_triton()


# Back-compat alias: older runtime versions imported this name.
triton_fused_attention = triton_attention
