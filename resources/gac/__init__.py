"""
GPU as Code (GaC) — Algorithmic Compute Abstraction

The GPU is a computational strategy, not a physical necessity.
Every GPU hardware feature has a software equivalent.
If the GPU is code, then any sufficiently sophisticated code can be a GPU.

Ghost Protocol Paper #1 — Artifact Virtual

Modules:
    kernels     — NumPy ACA primitives (CPU-only benchmarking)
    kernels_torch — PyTorch substrate-aware kernels (CPU vs CUDA)
    kernels_triton — Custom CUDA kernels via Triton (GPU JIT)
    planner     — Execution Synthesis Layer (operation → substrate routing)
    runtime     — Integration layer (wraps GLADIUS kernel with ACA routing)
"""

from .kernels import (
    matmul_tiled,
    matmul_strassen,
    softmax_fused,
    softmax_stable,
    softmax_online,
    attention_dense,
    attention_error,
    attention_block_sparse,
    compress_activations,
    decompress_activations,
)

try:
    from .runtime import (
        GaCRuntime,
        SubstrateType,
        get_runtime,
        wrap,
    )
except ImportError:
    # PyTorch not available — runtime requires torch
    GaCRuntime = None
    SubstrateType = None
    get_runtime = None
    wrap = None

__version__ = "0.3.0"
__all__ = [
    # NumPy primitives
    "matmul_tiled",
    "matmul_strassen", 
    "softmax_fused",
    "attention_block_sparse",
    "compress_activations",
    "decompress_activations",
    # Runtime
    "GaCRuntime",
    "SubstrateType",
    "get_runtime",
    "wrap",
]
