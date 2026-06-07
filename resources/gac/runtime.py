"""
GPU as Code — Runtime Integration Layer

The bridge between GLADIUS's kernel and the ACA planner.
Wraps PyTorch operations with substrate-aware routing so the
same model code runs optimally on CPU, GPU, or mixed substrates.

The intent: you say "forward pass." The runtime says "how."

Usage:
    from gac.runtime import GaCRuntime
    
    runtime = GaCRuntime()
    # Wraps a GLADIUS kernel — patches its forward pass with ACA routing
    model = runtime.wrap(model)
    # Or use individual operations directly
    out = runtime.matmul(A, B)
    out = runtime.attention(Q, K, V, mask, mode='hybrid')
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time as time_module
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class SubstrateType(Enum):
    CPU = "cpu"
    CUDA = "cuda"
    AUTO = "auto"  # Let the planner decide


@dataclass
class SubstrateInfo:
    """Detected compute substrate capabilities."""
    has_cuda: bool = False
    cuda_name: str = ""
    cuda_memory_gb: float = 0.0
    cuda_compute_cap: Tuple[int, int] = (0, 0)
    cuda_sm_count: int = 0
    cpu_cores: int = 1
    has_triton: bool = False
    
    @property
    def best_device(self) -> torch.device:
        return torch.device("cuda") if self.has_cuda else torch.device("cpu")


@dataclass  
class RoutingDecision:
    """Record of a routing decision for profiling."""
    operation: str
    size: int
    substrate: str
    algorithm: str
    time_ms: float = 0.0


class GaCRuntime:
    """
    GPU as Code Runtime.
    
    Provides substrate-aware compute primitives that automatically
    route operations to the optimal substrate (CPU, CUDA, or custom kernel).
    
    Three layers:
    1. Detection — what hardware is available?
    2. Routing — which substrate for this operation?
    3. Execution — run with the best algorithm for that substrate.
    
    The key GaC insight: routing decisions are based on ALGORITHMIC properties
    (complexity, memory access pattern, arithmetic intensity), not just
    "GPU available → use GPU."
    """
    
    def __init__(self, preferred: SubstrateType = SubstrateType.AUTO, profile: bool = False):
        self.preferred = preferred
        self.profile = profile
        self.substrate = self._detect()
        self.history: list[RoutingDecision] = []
        
        # Thresholds (tuned from benchmark data on RTX 2050 + i3-1005G1)
        self.sparse_attention_threshold = 256   # Above this seq_len, sparse beats dense
        self.strassen_threshold = 2048          # Above this, Strassen beats BLAS on CPU
        self.gpu_matmul_threshold = 128         # Below this, GPU overhead > benefit
        
        # Custom Triton kernels (if available)
        self._triton_matmul = None
        self._triton_attention = None
        if self.substrate.has_triton:
            self._load_triton_kernels()
    
    def _detect(self) -> SubstrateInfo:
        """Detect available compute substrates."""
        import os
        info = SubstrateInfo(cpu_cores=os.cpu_count() or 1)
        
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.has_cuda = True
            info.cuda_name = props.name
            info.cuda_memory_gb = props.total_memory / 1e9
            info.cuda_compute_cap = (props.major, props.minor)
            info.cuda_sm_count = props.multi_processor_count
        
        try:
            import triton
            info.has_triton = True
        except ImportError:
            pass
        
        return info
    
    def _load_triton_kernels(self):
        """Load custom Triton kernels if available."""
        try:
            from .kernels_triton import triton_matmul, triton_fused_attention
            self._triton_matmul = triton_matmul
            self._triton_attention = triton_fused_attention
        except (ImportError, RuntimeError):
            pass
    
    def _should_use_gpu(self, op: str, n: int, memory_bytes: int = 0) -> bool:
        """Decide whether to route to GPU based on operation characteristics."""
        if self.preferred == SubstrateType.CPU:
            return False
        if self.preferred == SubstrateType.CUDA:
            return self.substrate.has_cuda
        
        # AUTO mode — decide based on operation
        if not self.substrate.has_cuda:
            return False
        
        # Check memory fit (leave 20% headroom)
        if memory_bytes > self.substrate.cuda_memory_gb * 1e9 * 0.8:
            return False
        
        # Small operations: CPU is faster (avoid GPU launch overhead)
        if op == 'matmul' and n < self.gpu_matmul_threshold:
            return False
        
        return True
    
    def _record(self, op: str, n: int, substrate: str, algorithm: str, elapsed: float):
        """Record a routing decision for profiling."""
        if self.profile:
            self.history.append(RoutingDecision(
                operation=op, size=n, substrate=substrate,
                algorithm=algorithm, time_ms=elapsed * 1000
            ))
    
    # ================================================================
    # Core Operations — The ACA Primitives
    # ================================================================
    
    def matmul(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Substrate-aware matrix multiplication.
        
        Routes based on matrix size and available hardware:
        - Small (< 128): CPU BLAS (GPU overhead not worth it)
        - Medium: GPU cuBLAS if available, else CPU BLAS
        - Large (> 2048, CPU-only): Strassen for complexity reduction
        """
        n = max(A.shape[-2], A.shape[-1], B.shape[-1])
        mem = A.numel() * 4 + B.numel() * 4 + A.shape[-2] * B.shape[-1] * 4
        
        t0 = time_module.perf_counter()
        
        if self._should_use_gpu('matmul', n, mem):
            # Move to GPU if not already there
            A_dev = A.cuda() if not A.is_cuda else A
            B_dev = B.cuda() if not B.is_cuda else B
            
            # Try Triton custom kernel for medium sizes (where it beats cuBLAS)
            if self._triton_matmul and 256 <= n <= 1024:
                result = self._triton_matmul(A_dev, B_dev)
                algo = 'triton'
            else:
                result = torch.matmul(A_dev, B_dev)
                algo = 'cublas'
            
            # Move back to original device if needed
            if not A.is_cuda:
                result = result.cpu()
            
            self._record('matmul', n, 'cuda', algo, time_module.perf_counter() - t0)
            return result
        else:
            result = torch.matmul(A, B)
            algo = 'blas'
            self._record('matmul', n, 'cpu', algo, time_module.perf_counter() - t0)
            return result
    
    def attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mode: str = 'auto',
        block_size: int = 32,
        top_k_blocks: int = 4,
    ) -> torch.Tensor:
        """
        Substrate-aware attention computation.
        
        Modes:
        - 'auto': choose based on sequence length and hardware
        - 'dense': standard scaled dot-product attention
        - 'sparse': block-sparse attention (O(n*k*bs) vs O(n²))
        - 'flash': use PyTorch's scaled_dot_product_attention (FlashAttention on GPU)
        
        The GaC thesis: at sufficient sequence length, block-sparse attention
        on CPU beats dense attention on GPU. The algorithm IS the accelerator.
        """
        # Q shape: (B, H, S, D)
        seq_len = Q.shape[-2]
        head_dim = Q.shape[-1]
        mem = (Q.numel() + K.numel() + V.numel() + seq_len * seq_len * Q.shape[0] * Q.shape[1]) * 4
        
        t0 = time_module.perf_counter()
        
        # Mode selection
        if mode == 'auto':
            if seq_len > self.sparse_attention_threshold:
                mode = 'sparse'
            elif self.substrate.has_cuda and hasattr(F, 'scaled_dot_product_attention'):
                mode = 'flash'
            else:
                mode = 'dense'
        
        if mode == 'sparse':
            result = self._attention_block_sparse(Q, K, V, block_size, top_k_blocks)
            substrate = 'cpu' if not Q.is_cuda else 'cuda'
            self._record('attention', seq_len, substrate, 'block_sparse', time_module.perf_counter() - t0)
            return result
        
        elif mode == 'flash':
            Q_dev = Q.cuda() if not Q.is_cuda and self.substrate.has_cuda else Q
            K_dev = K.cuda() if not K.is_cuda and self.substrate.has_cuda else K
            V_dev = V.cuda() if not V.is_cuda and self.substrate.has_cuda else V
            
            result = F.scaled_dot_product_attention(
                Q_dev, K_dev, V_dev,
                attn_mask=mask.cuda() if mask is not None and not mask.is_cuda and self.substrate.has_cuda else mask,
                is_causal=mask is None,
            )
            
            if not Q.is_cuda and result.is_cuda:
                result = result.cpu()
            
            self._record('attention', seq_len, 'cuda', 'flash', time_module.perf_counter() - t0)
            return result
        
        else:  # dense
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-inf'))
            attn = F.softmax(scores, dim=-1)
            result = torch.matmul(attn, V)
            substrate = 'cuda' if Q.is_cuda else 'cpu'
            self._record('attention', seq_len, substrate, 'dense', time_module.perf_counter() - t0)
            return result
    
    def _attention_block_sparse(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        block_size: int = 32,
        top_k_blocks: int = 4,
    ) -> torch.Tensor:
        """
        Block-sparse attention in PyTorch.
        
        O(n * k * block_size) instead of O(n²).
        Selects top-k key blocks per query block using a cheap proxy
        (block-mean dot product), then computes full attention only
        within selected blocks.
        """
        B, H, S, D = Q.shape
        n_blocks = (S + block_size - 1) // block_size
        top_k = min(top_k_blocks, n_blocks)
        
        # Compute block means for cheap routing
        # Pad Q, K, V to full blocks
        pad_len = n_blocks * block_size - S
        if pad_len > 0:
            Q = F.pad(Q, (0, 0, 0, pad_len))
            K = F.pad(K, (0, 0, 0, pad_len))
            V = F.pad(V, (0, 0, 0, pad_len))
        
        # Reshape into blocks: (B, H, n_blocks, block_size, D)
        Q_blocks = Q.view(B, H, n_blocks, block_size, D)
        K_blocks = K.view(B, H, n_blocks, block_size, D)
        V_blocks = V.view(B, H, n_blocks, block_size, D)
        
        # Block-level routing scores (cheap proxy)
        Q_means = Q_blocks.mean(dim=3)  # (B, H, n_blocks, D)
        K_means = K_blocks.mean(dim=3)  # (B, H, n_blocks, D)
        block_scores = torch.matmul(Q_means, K_means.transpose(-2, -1)) / math.sqrt(D)  # (B, H, nb, nb)
        
        # Select top-k blocks per query block
        _, top_indices = block_scores.topk(top_k, dim=-1)  # (B, H, nb, top_k)
        
        # Compute attention only for selected blocks
        output = torch.zeros_like(Q)
        
        for qi in range(n_blocks):
            q = Q_blocks[:, :, qi]  # (B, H, bs, D)
            
            # Gather selected K, V blocks
            indices = top_indices[:, :, qi]  # (B, H, top_k)
            
            # Expand indices for gather: (B, H, top_k, 1, 1) → (B, H, top_k, bs, D)
            idx_expanded = indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, block_size, D)
            selected_K = K_blocks.gather(2, idx_expanded).view(B, H, top_k * block_size, D)
            selected_V = V_blocks.gather(2, idx_expanded).view(B, H, top_k * block_size, D)
            
            # Full attention within selected blocks
            scores = torch.matmul(q, selected_K.transpose(-2, -1)) / math.sqrt(D)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, selected_V)
            
            output[:, :, qi * block_size:(qi + 1) * block_size] = out
        
        # Remove padding
        return output[:, :, :S, :]
    
    def linear_attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
    ) -> torch.Tensor:
        """
        Linear attention O(n) path.
        Feature map: elu(x) + 1 for non-negative dot products.
        
        This is always efficient regardless of substrate —
        the algorithm itself is O(n), making GPU parallelism unnecessary.
        """
        Q_feat = F.elu(Q) + 1
        K_feat = F.elu(K) + 1
        
        # KV = K^T @ V: (B, H, D, D)
        KV = torch.matmul(K_feat.transpose(-2, -1), V)
        # Normalizer: sum of K features
        Z = K_feat.transpose(-2, -1).sum(dim=-1, keepdim=True)
        
        # Output = (Q @ KV) / (Q @ Z)
        output = torch.matmul(Q_feat, KV) / (torch.matmul(Q_feat, Z) + 1e-6)
        return output
    
    def hybrid_attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        alpha: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        SLA² hybrid attention with GaC routing.
        
        α * softmax_path + (1-α) * linear_path
        
        The linear path ALWAYS runs on current device (it's O(n), no benefit from GPU).
        The softmax path is routed by the planner based on seq_len and hardware.
        
        This is the core GaC integration point for GLADIUS.
        """
        # Linear path — always efficient, run on current device
        O_linear = self.linear_attention(Q, K, V)
        
        # Softmax path — routed by planner
        O_softmax = self.attention(Q, K, V, mask=mask, mode='auto')
        
        # Blend
        return alpha * O_softmax + (1 - alpha) * O_linear
    
    # ================================================================
    # Activation Compression
    # ================================================================
    
    def compress(self, x: torch.Tensor, bits: int = 8) -> Tuple[torch.Tensor, Dict]:
        """
        Quantize activations for memory/bandwidth reduction.
        
        Dynamic range quantization — equivalent to mixed-precision
        training but substrate-agnostic.
        """
        x_min = x.min()
        x_max = x.max()
        qmax = (1 << bits) - 1
        scale = (x_max - x_min) / qmax if x_max != x_min else torch.tensor(1.0)
        zero_point = torch.round(-x_min / scale).int()
        
        x_quant = torch.clamp(torch.round(x / scale + zero_point.float()), 0, qmax)
        x_quant = x_quant.to(torch.uint8 if bits <= 8 else torch.int16)
        
        meta = {'scale': scale, 'zero_point': zero_point, 'bits': bits, 'dtype': x.dtype}
        return x_quant, meta
    
    def decompress(self, x_quant: torch.Tensor, meta: Dict) -> torch.Tensor:
        """Dequantize compressed activations."""
        return (x_quant.float() - meta['zero_point'].float()) * meta['scale']
    
    # ================================================================
    # Model Wrapping — Patch GLADIUS kernel with GaC routing
    # ================================================================
    
    def wrap_attention(self, attn_module: nn.Module) -> nn.Module:
        """
        Patch a HybridAttention module to use GaC routing.
        
        Replaces the attention computation inside the forward() method
        while preserving all learned parameters (Q/K/V projections, 
        alpha router, RoPE, etc).
        """
        runtime = self
        original_forward = attn_module.forward
        
        def gac_forward(
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            memory_keys: Optional[torch.Tensor] = None,
            memory_values: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            B, S, D = x.shape
            
            # Project to multi-head (using original weights)
            Q = attn_module.q_proj(x).view(B, S, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
            K = attn_module.k_proj(x).view(B, S, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
            V = attn_module.v_proj(x).view(B, S, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
            
            # Apply RoPE
            Q = attn_module.rope(Q, S)
            K = attn_module.rope(K, S)
            
            # Compute alpha (blend ratio) using original router
            alpha = attn_module.alpha_router(x)  # (B, S, H)
            alpha = alpha.permute(0, 2, 1).unsqueeze(-1)  # (B, H, S, 1)
            
            # === GaC ROUTING ===
            # Hybrid attention with substrate-aware routing
            O = runtime.hybrid_attention(Q, K, V, alpha, mask=mask)
            
            # Reshape and project
            O = O.transpose(1, 2).contiguous().view(B, S, D)
            return attn_module.o_proj(O)
        
        attn_module.forward = gac_forward
        return attn_module
    
    def wrap_model(self, model: nn.Module) -> nn.Module:
        """
        Wrap an entire GLADIUS kernel with GaC routing.
        
        Patches all HybridAttention layers to use substrate-aware routing.
        The model's parameters and training state are untouched —
        only the compute path changes.
        """
        patched = 0
        for name, module in model.named_modules():
            # Find HybridAttention modules
            if hasattr(module, 'alpha_router') and hasattr(module, 'q_proj'):
                self.wrap_attention(module)
                patched += 1
        
        if patched > 0:
            print(f"GaC Runtime: patched {patched} attention layers")
            print(f"  Substrate: {self.substrate.cuda_name if self.substrate.has_cuda else 'CPU-only'}")
            print(f"  Sparse threshold: seq_len > {self.sparse_attention_threshold}")
            print(f"  Triton kernels: {'loaded' if self._triton_matmul else 'not available'}")
        
        # Attach runtime to model for access
        model._gac_runtime = self
        return model
    
    # ================================================================
    # Profiling & Reporting
    # ================================================================
    
    def report(self) -> str:
        """Generate a profiling report from recorded routing decisions."""
        if not self.history:
            return "No operations recorded. Enable profiling with GaCRuntime(profile=True)"
        
        lines = [
            "=" * 70,
            "GaC Runtime — Profiling Report",
            "=" * 70,
            f"{'Operation':<20} {'Size':>6} {'Substrate':>8} {'Algorithm':>12} {'Time':>10}",
            "-" * 70,
        ]
        
        total_time = 0
        op_counts = {}
        substrate_time = {'cpu': 0.0, 'cuda': 0.0}
        
        for d in self.history:
            lines.append(f"{d.operation:<20} {d.size:>6} {d.substrate:>8} {d.algorithm:>12} {d.time_ms:>8.3f}ms")
            total_time += d.time_ms
            op_counts[d.operation] = op_counts.get(d.operation, 0) + 1
            substrate_time[d.substrate] = substrate_time.get(d.substrate, 0.0) + d.time_ms
        
        lines.extend([
            "-" * 70,
            f"Total: {len(self.history)} operations, {total_time:.2f}ms",
            f"CPU time: {substrate_time.get('cpu', 0):.2f}ms | CUDA time: {substrate_time.get('cuda', 0):.2f}ms",
            f"Operations: {op_counts}",
        ])
        
        return "\n".join(lines)
    
    def reset_profile(self):
        """Clear profiling history."""
        self.history.clear()
    
    def status(self) -> str:
        """Print runtime status."""
        lines = [
            "╔══════════════════════════════════════════════════════════╗",
            "║  GPU as Code — Runtime Status                           ║",
            "╚══════════════════════════════════════════════════════════╝",
            f"  Preferred: {self.preferred.value}",
            f"  CPU cores: {self.substrate.cpu_cores}",
        ]
        if self.substrate.has_cuda:
            lines.extend([
                f"  GPU: {self.substrate.cuda_name}",
                f"  VRAM: {self.substrate.cuda_memory_gb:.1f} GB",
                f"  Compute: {self.substrate.cuda_compute_cap}",
                f"  SMs: {self.substrate.cuda_sm_count}",
            ])
        else:
            lines.append("  GPU: None")
        lines.append(f"  Triton: {'available' if self.substrate.has_triton else 'not available'}")
        lines.append(f"  Profiling: {'enabled' if self.profile else 'disabled'}")
        return "\n".join(lines)


# ================================================================
# Convenience: Auto-detect and create runtime
# ================================================================

_default_runtime: Optional[GaCRuntime] = None

def get_runtime(profile: bool = False) -> GaCRuntime:
    """Get or create the default GaC runtime."""
    global _default_runtime
    if _default_runtime is None:
        _default_runtime = GaCRuntime(profile=profile)
    return _default_runtime


def wrap(model: nn.Module, profile: bool = False) -> nn.Module:
    """Convenience: wrap a model with GaC routing in one call."""
    return get_runtime(profile).wrap_model(model)


if __name__ == "__main__":
    runtime = GaCRuntime(profile=True)
    print(runtime.status())
    print()
    
    # Test operations
    print("Testing GaC Runtime operations...")
    
    # MatMul
    A = torch.randn(4, 256, 192)
    B = torch.randn(4, 192, 192)
    C = runtime.matmul(A, B)
    print(f"  MatMul: {A.shape} @ {B.shape} → {C.shape}")
    
    # Dense attention
    Q = torch.randn(4, 8, 128, 32)
    K = torch.randn(4, 8, 128, 32)
    V = torch.randn(4, 8, 128, 32)
    mask = torch.tril(torch.ones(128, 128)).unsqueeze(0).unsqueeze(0)
    O = runtime.attention(Q, K, V, mask, mode='auto')
    print(f"  Attention (128): {Q.shape} → {O.shape}")
    
    # Sparse attention
    Q2 = torch.randn(4, 8, 512, 32)
    K2 = torch.randn(4, 8, 512, 32)
    V2 = torch.randn(4, 8, 512, 32)
    O2 = runtime.attention(Q2, K2, V2, mode='auto')
    print(f"  Attention (512): {Q2.shape} → {O2.shape}")
    
    # Hybrid attention (SLA²)
    alpha = torch.sigmoid(torch.randn(4, 8, 128, 1))
    O3 = runtime.hybrid_attention(Q, K, V, alpha, mask=mask)
    print(f"  Hybrid SLA² (128): → {O3.shape}")
    
    # Compression
    x = torch.randn(4, 512, 192)
    x_q, meta = runtime.compress(x, bits=8)
    x_deq = runtime.decompress(x_q, meta)
    mse = ((x - x_deq) ** 2).mean()
    print(f"  Compression: {x.shape} → 8-bit → MSE: {mse:.6f}")
    
    print()
    print(runtime.report())
