# GPU as Code (GaC) - Implementation

## The thesis, stated so it can be tested
Many GPU techniques are algorithms (tiling, online softmax, sparsity, quantisation) and can be
implemented in software on any substrate. The practical question is **where the crossover is on
a given machine**, so GaC measures it instead of assuming it (`calibrator.py`).

Theorem 1 in the paper (an asymptotically cheaper algorithm eventually beats a faster constant
factor) is true but says nothing about *when*. On the one GPU we have calibrated (RTX 2050), the
crossover for block-sparse CPU attention versus dense GPU attention is **not reached up to
n = 2048** (see below). The thesis therefore remains an open, measurable question here, not a
confirmed result.

## Architecture
```
Intent layer      "run attention for this model"
Planner           planner.py   - calibration-driven substrate/algorithm choice
Algorithms        kernels*.py  - tiled/Strassen matmul, online softmax, block-sparse attention, quantisation
Runtime           runtime.py   - substrate-aware ops, model wrapping hook
Calibrator        calibrator.py- measures every candidate, derives thresholds (JSON)
```

## Files and honest status
| File | Purpose | Status |
|------|---------|--------|
| `kernels.py` | NumPy primitives | Tested (`tests/test_gac.py`); causal/diagonal-aware sparse attention, real bit packing, true online softmax |
| `kernels_torch.py` | PyTorch cross-substrate kernels | Written, not covered by automated tests |
| `kernels_triton.py` | Triton CUDA kernels | Written, **uncalibrated**, opt-in (`GaCRuntime(use_triton=True)`) |
| `calibrator.py` | Measurement -> routing rules | Routing/threshold logic tested against the committed RTX 2050 data; benchmarks need torch |
| `planner.py` | Planning | Tested; exact algorithms only unless `allow_approximate=True` and calibration supports it |
| `runtime.py` | Runtime ops + `wrap_model` | Algorithms validated through NumPy twins; torch paths have tests that run when torch is installed |
| `deploy_victus.sh` | Remote deploy / calibration | Parametrised by env vars |

## Measured results

### RTX 2050 calibration (`calibration_rtx2050.json`, single head, d=64, fp32, unbatched)
| n | CUDA dense attention | CPU dense | CPU block-sparse | winner |
|---|---|---|---|---|
| 256 | 0.08 ms | 0.12 ms | 0.73 ms | CUDA dense |
| 512 | 0.12 ms | 0.38 ms | 1.86 ms | CUDA dense |
| 1024 | 0.30 ms | 2.13 ms | 3.45 ms | CUDA dense |
| 2048 | 1.05 ms | 21.9 ms | 6.75 ms | CUDA dense (CPU sparse beats CPU dense only here) |

Derived rules: matmul on CUDA from n >= 128; attention: always CUDA dense in the measured range.
Not measured by this file: batched multi-head shapes, memory-limited regimes (where sparse or
flash-style attention matter on a 4 GB card), Strassen, Triton. Re-run `python calibrator.py` to
extend it.

### NumPy sparse attention: speed AND error (CPU sandbox; your machine will differ)
```
 SeqLen |  Dense  |  Sparse | Speedup | RelErr (i.i.d. data) | RelErr (locality-structured data)
    128 |  0.30ms |  0.61ms |  0.49x  |  0.000 (exact: all blocks) | 0.000
    256 |  1.01ms |  1.05ms |  0.96x  |  1.006 | 0.000
    512 |  4.94ms |  2.02ms |  2.44x  |  1.672 | 0.175
   1024 | 13.66ms |  3.01ms |  4.54x  |  2.494 | 0.203
```
Sparse attention is an **approximation**. On i.i.d. random data it is a poor one; on data with
locality it can be close. Always read the error column next to the speed column. (The earlier
README quoted 5.77x at 1024 on a different CPU without error; that figure was speed-only.)

## How to use
```python
from gac.runtime import GaCRuntime
rt = GaCRuntime(calibration="calibration_rtx2050.json")      # thresholds from measurements
out = rt.attention(Q, K, V, causal=True)                     # exact; same semantics in every mode
# opt in to the approximation explicitly:
rt = GaCRuntime(calibration="...", allow_approximate=True)
```
Attention semantics are identical in all modes: `mask=None, causal=False` is full attention;
`causal=True` is lower-triangular; `mask` is a 0/1 keep-mask.

`wrap_model(model)` patches modules that expose `set_attention_impl(fn)` (GLADIUS v7 does) and the
legacy `HybridAttention` (q_proj + alpha_router). It warns if it patched nothing.

## Development
- Tests: `python -m unittest discover tests` (torch-dependent tests skip automatically)
- Calibrate a new machine: `python calibrator.py calibration_<machine>.json`
