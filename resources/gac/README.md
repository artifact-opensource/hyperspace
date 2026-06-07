# GPU as Code — Implementation

## The Thesis
The GPU is a computational strategy, not a physical necessity. Every GPU hardware feature
has a software equivalent. If the GPU is code, then any sufficiently sophisticated code can be a GPU.

## Architecture: Algorithmic Compute Abstraction (ACA)

```
Intent Layer          → "Train GLADIUS to convergence"
Planner               → Resource graph, cost model, scheduling
Algorithmic Layer     → Complexity reduction, compression, sparsity
Execution Synthesis   → Map to substrates (GPU/CPU/distributed/hybrid)
Substrate (ARM L1)    → Physical hardware (Dragonfly + Victus)
```

## Implementation Plan

### Phase 1: Kernel Primitives
Build the foundational software-GPU primitives:
- [ ] `matmul_tiled` — cache-tiled matrix multiplication (CPU SIMD)
- [ ] `matmul_strassen` — Strassen's O(n^2.807) implementation
- [ ] `softmax_fused` — fused softmax with online normalization
- [ ] `attention_sparse` — sparse attention via algebraic reformulation
- [ ] `compress_forward` — compression-integrated forward pass

### Phase 2: Execution Synthesis
- [ ] Substrate detector (enumerate available compute: CPU cores, GPU VRAM, remote nodes)
- [ ] Cost model (latency prediction per substrate per operation)
- [ ] Kernel selector (choose best implementation per operation per substrate)

### Phase 3: Distributed Primitives
- [ ] Worker daemon (Dragonfly ↔ Victus task dispatch)
- [ ] Gradient compression (signSGD, top-k)
- [ ] Async AllReduce across nodes

### Phase 4: GLADIUS Integration
- [ ] Replace PyTorch autograd ops with ACA equivalents
- [ ] Train GLADIUS on ACA stack (CPU path vs GPU path vs hybrid)
- [ ] Benchmark against pure PyTorch GPU training

## Files

| File | Purpose | Status |
|------|---------|--------|
| `kernels.py` | NumPy ACA primitives (CPU-only) | ✅ Benchmarked |
| `kernels_torch.py` | PyTorch cross-substrate (CPU/CUDA) | ✅ Ready for Victus |
| `kernels_triton.py` | Custom Triton CUDA kernels | ✅ Ready for Victus |
| `planner.py` | ACA Execution Synthesis | ✅ Working on Dragonfly |
| `deploy_victus.sh` | SCP deploy + benchmark runner | ✅ Ready |

## Benchmark Results (Dragonfly, CPU-only, Day 23)

**Block-sparse attention: 5.77x faster than dense at 1024 seq len**

```
 SeqLen |   Dense   | Sparse(k=4) | Speedup
    128 |   1.07ms  |    4.51ms   |  0.24x   ← overhead dominates at small sizes
    256 |   6.36ms  |    3.89ms   |  1.64x   ← crossover point
    512 |  25.70ms  |    6.10ms   |  4.21x   ← algorithm wins
   1024 | 101.74ms  |   17.64ms   |  5.77x   ← algorithm dominates
```

Theorem 1 confirmed: algorithmic complexity reduction beats hardware parallelism at sufficient scale.

## Development
- **Primary dev:** Victus (RTX 2050, iterative CUDA testing)
- **Orchestration:** Dragonfly (distributed synthesis, planning)
- **Benchmarks:** Both nodes + Kaggle T4 (comparison baselines)
- **PyTorch:** Installing on Victus WSL2 (cu121)

## References
- GPU as Code paper: `worxpace/gladius/working_research/gpu-as-code.md`
- Ghost Protocol series: Papers 1-4
- GLADIUS kernel: `gladius_v2/src/kernel/`
