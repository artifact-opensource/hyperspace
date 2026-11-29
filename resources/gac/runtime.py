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
import os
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
    
    def __init__(self, preferred: SubstrateType = SubstrateType.AUTO, profile: bool = False,
                 calibration=None, allow_approximate: bool = False, use_triton: bool = False):
        """
        calibration:       a Calibrator or a path to a calibration JSON. Thresholds come
                           from its MEASUREMENTS (see Calibrator.thresholds()).
        allow_approximate: let mode='auto' use block-sparse attention (an approximation)
                           when calibration says it is faster. Off by default.
        use_triton:        opt in to the custom Triton kernels (not yet calibrated).
        """
        self.preferred = preferred
        self.profile = profile
        self.allow_approximate = allow_approximate
        self.use_triton = use_triton
        self.substrate = self._detect()
        self.history: list[RoutingDecision] = []

        # Switch points. None = never switch. Defaults are conservative; a calibration
        # file overrides them with measured values.
        self.sparse_attention_threshold: Optional[int] = None
        self.strassen_threshold: Optional[int] = None      # no Strassen path in the torch runtime
        self.gpu_matmul_threshold: float = 128             # default; overridden by calibration
        self.calibration = None
        if isinstance(calibration, (str, os.PathLike)):
            from .calibrator import Calibrator
            calibration = Calibrator.load(str(calibration))
        if calibration is not None:
            self.calibration = calibration
            t = calibration.thresholds()
            self.sparse_attention_threshold = t['sparse_attention_threshold']
            self.strassen_threshold = t['strassen_threshold']
            if t['gpu_matmul_threshold'] is not None:
                self.gpu_matmul_threshold = t['gpu_matmul_threshold']
            elif calibration.has_cuda:
                self.gpu_matmul_threshold = math.inf       # measured: CPU won at every size

        # Custom Triton kernels (opt-in)
        self._triton_matmul = None
        self._triton_attention = None
        if self.use_triton and self.substrate.has_triton:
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
            from .kernels_triton import triton_matmul, triton_attention
            self._triton_matmul = triton_matmul
            self._triton_attention = triton_attention
        except (ImportError, RuntimeError) as e:  # do not fail silently: say why Triton is off
            import warnings
            warnings.warn(f"GaC: Triton kernels unavailable ({type(e).__name__}: {e})")
    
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
        Thresholds come from calibration when supplied (see __init__).
        """
        n = max(A.shape[-2], A.shape[-1], B.shape[-1])
        mem = A.numel() * 4 + B.numel() * 4 + A.shape[-2] * B.shape[-1] * 4
        
        t0 = time_module.perf_counter()
        
        if self._should_use_gpu('matmul', n, mem):
            # Move to GPU if not already there
            A_dev = A.cuda() if not A.is_cuda else A
            B_dev = B.cuda() if not B.is_cuda else B
            
            # Opt-in Triton kernel (2-D only; not calibrated, so never chosen by default)
            if self._triton_matmul and A_dev.dim() == 2 and B_dev.dim() == 2 and 256 <= n <= 1024:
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
    
    def _move(self, x: torch.Tensor) -> torch.Tensor:
        """Move to GPU only when the caller explicitly asked for CUDA (no hidden transfers)."""
        if self.preferred == SubstrateType.CUDA and self.substrate.has_cuda and not x.is_cuda:
            return x.cuda()
        return x

    def attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mode: str = 'auto',
        block_size: int = 32,
        top_k_blocks: int = 4,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Substrate-aware attention. Q, K, V: (B, H, S, D).

        Semantics are identical in EVERY mode:
          * mask=None, causal=False  -> full (bidirectional) attention
          * causal=True              -> position i attends to positions <= i
          * mask                     -> boolean / 0-1 KEEP mask (nonzero = attend),
                                        broadcastable to (B, H, S, S); combined with causal.
                                        (Additive float masks are not supported.)

        Modes:
          'auto'   exact fused SDPA, unless allow_approximate and calibration says
                   block-sparse is faster at this length (and no explicit mask is given)
          'dense'  explicit softmax(QK^T)V
          'flash'  torch scaled_dot_product_attention (fused/FlashAttention when available)
          'sparse' block-sparse APPROXIMATION (mask not supported; causal supported)
        """
        seq_len = Q.shape[-2]
        head_dim = Q.shape[-1]
        t0 = time_module.perf_counter()

        if mode == 'auto':
            sparse_ok = (self.allow_approximate and self.sparse_attention_threshold is not None
                         and seq_len >= self.sparse_attention_threshold and mask is None)
            if sparse_ok:
                mode = 'sparse'
            elif hasattr(F, 'scaled_dot_product_attention'):
                mode = 'flash'
            else:
                mode = 'dense'

        if mode == 'sparse':
            if mask is not None:
                raise ValueError("block-sparse attention does not support an explicit mask; use causal=True or another mode")
            result = self._attention_block_sparse(Q, K, V, block_size, top_k_blocks, causal=causal)
            self._record('attention', seq_len, 'cuda' if Q.is_cuda else 'cpu', 'block_sparse',
                         time_module.perf_counter() - t0)
            return result

        if mode == 'flash':
            Qd, Kd, Vd = self._move(Q), self._move(K), self._move(V)
            if mask is not None:
                keep = self._move(mask) if mask.dtype == torch.bool else self._move(mask) != 0
                if causal:
                    keep = keep & torch.ones(seq_len, seq_len, dtype=torch.bool, device=Qd.device).tril()
                result = F.scaled_dot_product_attention(Qd, Kd, Vd, attn_mask=keep)
            else:
                result = F.scaled_dot_product_attention(Qd, Kd, Vd, is_causal=causal)
            self._record('attention', seq_len, 'cuda' if result.is_cuda else 'cpu', 'flash',
                         time_module.perf_counter() - t0)
            return result

        # dense
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        if causal:
            tri = torch.ones(seq_len, seq_len, dtype=torch.bool, device=Q.device).tril()
            scores = scores.masked_fill(~tri, float('-inf'))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        result = torch.matmul(F.softmax(scores, dim=-1), V)
        self._record('attention', seq_len, 'cuda' if Q.is_cuda else 'cpu', 'dense', time_module.perf_counter() - t0)
        return result

    def _attention_block_sparse(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        block_size: int = 32,
        top_k_blocks: int = 4,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Block-sparse attention (APPROXIMATE): each query block attends to its own block
        plus the highest-scoring other blocks (block-mean proxy), `top_k_blocks` in total.
        Padding keys are masked; with causal=True future keys are masked exactly.
        Equals dense attention when top_k_blocks >= number of blocks.
        """
        B, H, S, D = Q.shape
        nb = (S + block_size - 1) // block_size
        k_eff = min(top_k_blocks, nb)
        pad = nb * block_size - S
        if pad > 0:
            Q = F.pad(Q, (0, 0, 0, pad))
            K = F.pad(K, (0, 0, 0, pad))
            V = F.pad(V, (0, 0, 0, pad))
        Qb = Q.reshape(B, H, nb, block_size, D)      # reshape, not view: inputs are often non-contiguous
        Kb = K.reshape(B, H, nb, block_size, D)
        Vb = V.reshape(B, H, nb, block_size, D)

        valid = (torch.arange(nb * block_size, device=Q.device) < S).to(Q.dtype).view(1, 1, nb, block_size, 1)
        counts = valid.sum(dim=3).clamp_min(1)
        Qm = (Qb * valid).sum(dim=3) / counts
        Km = (Kb * valid).sum(dim=3) / counts
        bscores = torch.matmul(Qm, Km.transpose(-2, -1)) / math.sqrt(D)          # (B,H,nb,nb)
        eye = torch.eye(nb, dtype=torch.bool, device=Q.device)
        bscores = bscores.masked_fill(eye, float('inf'))                          # always keep own block
        if causal:
            future = torch.ones(nb, nb, dtype=torch.bool, device=Q.device).triu(1)
            bscores = bscores.masked_fill(future, float('-inf'))
        top_idx = bscores.topk(k_eff, dim=-1).indices                            # (B,H,nb,k)

        pos = torch.arange(block_size, device=Q.device)
        outs = []
        for qi in range(nb):
            idx = top_idx[:, :, qi]                                               # (B,H,k)
            gi = idx[..., None, None].expand(-1, -1, -1, block_size, D)
            selK = Kb.gather(2, gi).reshape(B, H, k_eff * block_size, D)
            selV = Vb.gather(2, gi).reshape(B, H, k_eff * block_size, D)
            key_pos = (idx[..., None] * block_size + pos).reshape(B, H, k_eff * block_size)
            q_pos = qi * block_size + pos
            scores = torch.matmul(Qb[:, :, qi], selK.transpose(-2, -1)) / math.sqrt(D)
            invalid = key_pos[:, :, None, :] >= S                                 # padded keys
            if causal:
                invalid = invalid | (key_pos[:, :, None, :] > q_pos[None, None, :, None])
            scores = scores.masked_fill(invalid, float('-inf'))
            outs.append(torch.matmul(F.softmax(scores, dim=-1), selV))
        out = torch.stack(outs, dim=2).reshape(B, H, nb * block_size, D)
        return out[:, :, :S, :]

    def linear_attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        causal: bool = False, chunk: int = 64,
    ) -> torch.Tensor:
        """
        Linear attention with feature map elu(x)+1. O(n) in sequence length.

        causal=False: global KV summary (bidirectional).
        causal=True : exact causal version via chunked running state (the plain global
                      summary would leak future tokens into the past).
        """
        Qf = F.elu(Q) + 1
        Kf = F.elu(K) + 1
        if not causal:
            KV = torch.matmul(Kf.transpose(-2, -1), V)
            Z = Kf.transpose(-2, -1).sum(dim=-1, keepdim=True)
            return torch.matmul(Qf, KV) / (torch.matmul(Qf, Z) + 1e-6)
        B, H, S, D = Q.shape
        state = Q.new_zeros(B, H, D, V.shape[-1])
        z = Q.new_zeros(B, H, D)
        outs = []
        for s0 in range(0, S, chunk):
            q, k, v = Qf[:, :, s0:s0 + chunk], Kf[:, :, s0:s0 + chunk], V[:, :, s0:s0 + chunk]
            intra = torch.matmul(q, k.transpose(-2, -1)).tril()
            num = torch.matmul(q, state) + torch.matmul(intra, v)
            den = torch.matmul(q, z.unsqueeze(-1)).squeeze(-1) + intra.sum(dim=-1)
            outs.append(num / (den.unsqueeze(-1) + 1e-6))
            state = state + torch.matmul(k.transpose(-2, -1), v)
            z = z + k.sum(dim=2)
        return torch.cat(outs, dim=2)

    def hybrid_attention(
        self,
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        alpha: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        SLA^2-style hybrid:  alpha * softmax_path + (1 - alpha) * linear_path.
        Both paths honour `causal`, so a causal LM does not leak future tokens.
        """
        O_linear = self.linear_attention(Q, K, V, causal=causal)
        O_softmax = self.attention(Q, K, V, mask=mask, mode='auto', causal=causal)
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
        scale = (x_max - x_min) / qmax if x_max != x_min else torch.ones((), device=x.device, dtype=x.dtype)
        zero_point = torch.clamp(torch.round(-x_min / scale), 0, qmax).int()
        
        x_quant = torch.clamp(torch.round(x / scale + zero_point.float()), 0, qmax)
        x_quant = x_quant.to(torch.uint8 if bits <= 8 else torch.int32)
        
        meta = {'scale': scale, 'zero_point': zero_point, 'bits': bits, 'dtype': x.dtype}
        return x_quant, meta
    
    def decompress(self, x_quant: torch.Tensor, meta: Dict) -> torch.Tensor:
        """Dequantize compressed activations."""
        return (x_quant.float() - meta['zero_point'].float()) * meta['scale']
    
    # ================================================================
    # Model Wrapping — Patch GLADIUS kernel with GaC routing
    # ================================================================
    
    def wrap_attention(self, attn_module: nn.Module, causal: bool = True) -> nn.Module:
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
            if memory_keys is not None or memory_values is not None:
                raise NotImplementedError("GaC wrapper does not implement memory keys/values; refusing to drop them silently")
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
            O = runtime.hybrid_attention(Q, K, V, alpha, mask=mask, causal=causal)
            
            # Reshape and project
            O = O.transpose(1, 2).contiguous().view(B, S, D)
            return attn_module.o_proj(O)
        
        attn_module.forward = gac_forward
        return attn_module
    
    def attention_fn(self, mode: str = 'auto'):
        """A callable fn(Q, K, V, causal) -> out for modules that expose set_attention_impl()."""
        return lambda Q, K, V, causal=True: self.attention(Q, K, V, mode=mode, causal=causal)

    def wrap_model(self, model: nn.Module, causal: bool = True) -> nn.Module:
        """
        Wrap an entire GLADIUS kernel with GaC routing.
        
        Patches all HybridAttention layers to use substrate-aware routing.
        The model's parameters and training state are untouched —
        only the compute path changes.
        """
        patched = 0
        for name, module in model.named_modules():
            if hasattr(module, 'set_attention_impl'):          # GLADIUS v7 and any module with the hook
                module.set_attention_impl(self.attention_fn())
                patched += 1
            elif hasattr(module, 'alpha_router') and hasattr(module, 'q_proj'):   # legacy HybridAttention
                self.wrap_attention(module, causal=causal)
                patched += 1
        
        if patched == 0:
            import warnings
            warnings.warn("GaC Runtime: wrap_model found no attention modules to patch "
                          "(need set_attention_impl() or q_proj+alpha_router)")
        if patched > 0:
            print(f"GaC Runtime: patched {patched} attention layers")
            print(f"  Substrate: {self.substrate.cuda_name if self.substrate.has_cuda else 'CPU-only'}")
            print(f"  Sparse threshold: {self.sparse_attention_threshold} "
                  f"(approximate; used only with allow_approximate=True)")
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
