"""
GPU as Code — Execution Synthesis Layer
ACA Planner: maps computational intent to optimal substrate.

It decides where an operation runs and with which algorithm. Decisions come from
MEASUREMENTS when a Calibrator (or calibration JSON) is supplied; without one
it falls back to conservative, exact defaults (BLAS / cuBLAS / dense or flash
attention) and never picks an approximate or unmeasured algorithm on its own.
"""

import time
import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class Substrate(Enum):
    CPU = "cpu"
    CUDA = "cuda"
    DISTRIBUTED = "distributed"


@dataclass
class SubstrateProfile:
    """Profile of an available compute substrate."""
    name: str
    substrate: Substrate
    # Compute
    cores: int = 0
    clock_ghz: float = 0.0
    flops_fp32: float = 0.0  # GFLOPS
    # Memory
    memory_gb: float = 0.0
    bandwidth_gbps: float = 0.0
    # Network (for distributed)
    latency_us: float = 0.0
    throughput_gbps: float = 0.0
    

@dataclass
class OperationProfile:
    """Profile of a computational operation."""
    name: str
    # Compute characteristics
    flops: int = 0
    memory_bytes: int = 0
    arithmetic_intensity: float = 0.0  # flops / bytes
    # Parallelism
    data_parallel: bool = True
    reduction_required: bool = False
    # Sizes
    input_shape: tuple = ()
    output_shape: tuple = ()


@dataclass
class ExecutionPlan:
    """A plan for executing an operation on a substrate."""
    operation: str
    substrate: Substrate
    estimated_time_ms: float
    estimated_memory_mb: float
    algorithm: str  # which implementation to use
    notes: str = ""


class ACAPlanner:
    """
    Algorithmic Compute Abstraction Planner.
    
    Maps operations to substrates based on:
    1. Available resources
    2. Operation characteristics 
    3. Historical performance data
    
    This is the 'Intent Layer' from the GaC paper.
    """
    
    def __init__(self, calibration=None):
        """
        calibration: a Calibrator, a path to a calibration JSON, or None.
        """
        self.substrates: Dict[str, SubstrateProfile] = {}
        self.history: List[Dict] = []
        self.calibration = None
        self.thresholds: Dict = {}
        self._detect_substrates()
        if isinstance(calibration, (str, os.PathLike)):
            try:
                from .calibrator import Calibrator
            except ImportError:  # run as a script
                from calibrator import Calibrator
            calibration = Calibrator.load(str(calibration))
        if calibration is not None:
            self.calibration = calibration
            self.thresholds = calibration.thresholds()
    
    def _detect_substrates(self):
        """Auto-detect available compute substrates."""
        import platform
        
        # CPU is always available
        cpu_cores = os.cpu_count() or 1
        self.substrates['cpu'] = SubstrateProfile(
            name=f"{platform.processor() or 'CPU'} ({cpu_cores} cores)",
            substrate=Substrate.CPU,
            cores=cpu_cores,
        )
        
        # Check for CUDA
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_properties(0)
                self.substrates['cuda'] = SubstrateProfile(
                    name=gpu.name,
                    substrate=Substrate.CUDA,
                    cores=gpu.multi_processor_count,
                    memory_gb=gpu.total_memory / 1e9,
                )
        except ImportError:
            pass
    
    def profile_operation(self, op_name: str, n: int, d: int = 64) -> OperationProfile:
        """Profile an operation to understand its compute characteristics."""
        profiles = {
            'matmul': OperationProfile(
                name='matmul',
                flops=2 * n * n * n,  # O(n³) for n×n matmul
                memory_bytes=3 * n * n * 4,  # 3 matrices × float32
                arithmetic_intensity=(2 * n * n * n) / (3 * n * n * 4),
                data_parallel=True,
                reduction_required=True,
                input_shape=(n, n),
                output_shape=(n, n),
            ),
            'attention_dense': OperationProfile(
                name='attention_dense',
                flops=2 * n * n * d + n * n,  # QK^T + softmax + AV
                memory_bytes=(3 * n * d + n * n) * 4,  # Q,K,V + attention matrix
                arithmetic_intensity=(2 * n * n * d) / ((3 * n * d + n * n) * 4),
                data_parallel=True,
                reduction_required=True,
                input_shape=(n, d),
                output_shape=(n, d),
            ),
            'attention_sparse': OperationProfile(
                name='attention_sparse',
                flops=2 * n * 4 * 32 * d,  # top_k=4, block_size=32
                memory_bytes=(3 * n * d + n * 4 * 32) * 4,
                arithmetic_intensity=(2 * n * 4 * 32 * d) / ((3 * n * d) * 4),
                data_parallel=True,
                reduction_required=True,
                input_shape=(n, d),
                output_shape=(n, d),
            ),
        }
        return profiles.get(op_name, OperationProfile(name=op_name))
    
    def plan(self, op_name: str, n: int, d: int = 64, allow_approximate: bool = False) -> ExecutionPlan:
        """
        Plan one operation.

        With calibration: the substrate/algorithm is the measured winner for this
        size (Calibrator.route), restricted to substrates that exist on THIS machine.
        Without calibration: exact defaults only.

        Approximate algorithms (block-sparse attention) are used only if
        allow_approximate=True AND the calibration says sparse beats the exact
        paths for this size, or exact attention would not fit in memory.
        """
        has_cuda = 'cuda' in self.substrates
        cuda_mem_mb = self.substrates['cuda'].memory_gb * 1024 if has_cuda else 0
        prof_name = 'attention_dense' if op_name.startswith('attention') else op_name
        op = self.profile_operation(prof_name, n, d)
        memory_mb = op.memory_bytes / 1e6
        measured = None
        if self.calibration is not None:
            kind = 'matmul' if op_name == 'matmul' else 'attention' if op_name.startswith('attention') else None
            if kind:
                measured = self.calibration.route(kind, n)
                if measured['substrate'] == 'cuda' and not has_cuda:
                    measured = None  # calibration was taken on a different machine

        def est(default_ms: float) -> float:
            return measured['est_ms'] if measured and measured['est_ms'] > 0 else default_ms

        if op_name == 'matmul':
            if measured:
                sub = Substrate.CUDA if measured['substrate'] == 'cuda' else Substrate.CPU
                algo = {'cublas': 'cublas', 'blas': 'blas', 'strassen': 'strassen'}.get(measured['algorithm'], 'blas')
                return ExecutionPlan(op_name, sub, est(op.flops / 5e9), memory_mb, algo,
                                     notes='Measured winner from calibration')
            if has_cuda and n >= 128 and memory_mb < cuda_mem_mb * 0.8:
                return ExecutionPlan(op_name, Substrate.CUDA, op.flops / 5e9, memory_mb, 'cublas',
                                     notes='Uncalibrated default: cuBLAS for n>=128 that fits in VRAM')
            return ExecutionPlan(op_name, Substrate.CPU, op.flops / 1e10, memory_mb, 'blas',
                                 notes='Uncalibrated default: BLAS (Strassen is only used if calibration measured it faster)')

        if op_name.startswith('attention'):
            dense_fits = (not has_cuda) or memory_mb < cuda_mem_mb * 0.8
            sparse_thr = self.thresholds.get('sparse_attention_threshold') if self.thresholds else None
            use_sparse = (allow_approximate and (
                (sparse_thr is not None and n >= sparse_thr) or (has_cuda and not dense_fits)))
            if use_sparse:
                sub = Substrate.CUDA if has_cuda and not dense_fits else Substrate.CPU
                return ExecutionPlan(op_name, sub, est(n * 4 * 32 * d / 1e7), memory_mb * 0.3, 'block_sparse',
                                     notes='APPROXIMATE: calibration/memory justifies sparse; verify output quality')
            if measured:
                sub = Substrate.CUDA if measured['substrate'] == 'cuda' else Substrate.CPU
                algo = measured['algorithm']
                if algo == 'block_sparse':        # measured fastest but approximate: stay exact
                    algo = 'dense'
                return ExecutionPlan(op_name, sub, est(op.flops / 1e9), memory_mb, algo,
                                     notes='Measured winner from calibration (exact algorithm)')
            if has_cuda and dense_fits:
                return ExecutionPlan(op_name, Substrate.CUDA, op.flops / 5e9, memory_mb, 'dense',
                                     notes='Uncalibrated default: exact attention on GPU')
            return ExecutionPlan(op_name, Substrate.CUDA if has_cuda else Substrate.CPU, op.flops / 1e10,
                                 min(memory_mb, 3 * n * d * 4 / 1e6), 'flash_tiled',
                                 notes='Exact tiled attention: O(n) memory when the n x n matrix does not fit')

        return ExecutionPlan(op_name, Substrate.CUDA if has_cuda else Substrate.CPU,
                             op.flops / 1e9, memory_mb, 'default')

    def report(self):
        """Print substrate detection report."""
        print("=" * 60)
        print("ACA Planner — Substrate Report")
        print("=" * 60)
        for name, profile in self.substrates.items():
            print(f"\n  [{name.upper()}] {profile.name}")
            print(f"    Cores: {profile.cores}")
            if profile.memory_gb > 0:
                print(f"    Memory: {profile.memory_gb:.1f} GB")
        print()
    
    def plan_training(self, model_params: int, batch_size: int, seq_len: int, d_model: int,
                      n_layers: int = 6, n_heads: int = 8, ffn_dim: Optional[int] = None):
        """
        Rough FORWARD-pass plan (backward is ~2x forward). Estimates are coarse:
        per-head attention time is scaled linearly by batch*heads, which has not
        been validated against measurements.
        """
        ffn_dim = ffn_dim or 4 * d_model
        tokens = batch_size * seq_len
        plans = []
        for layer in range(n_layers):
            attn = self.plan('attention_dense', seq_len, d_model // n_heads)
            attn.estimated_time_ms *= batch_size * n_heads
            plans.append(('attention', layer, attn))
            ffn = self.plan('matmul', d_model)
            ffn.estimated_time_ms = (2 * 2 * tokens * d_model * ffn_dim) / 5e9   # two matmuls, 5 GFLOP/ms
            plans.append(('ffn', layer, ffn))
        total_time = sum(p[2].estimated_time_ms for p in plans)
        peak_mem = max(p[2].estimated_memory_mb for p in plans) * batch_size * n_heads
        print(f"\nTraining plan (forward only, rough): {model_params/1e6:.1f}M params, batch={batch_size}, seq={seq_len}")
        print(f"  Layers: {n_layers}, heads: {n_heads}, ops: {len(plans)}")
        print(f"  Est. forward time: {total_time:.1f} ms | peak attention working set ~ {peak_mem:.0f} MB")
        print(f"  Substrates used: {sorted(set(p[2].substrate.value for p in plans))}")
        return plans


if __name__ == "__main__":
    import sys
    planner = ACAPlanner(sys.argv[1] if len(sys.argv) > 1 else None)   # optional calibration JSON
    planner.report()
    
    # Plan various operations
    print("=" * 60)
    print("ACA Planner — Execution Plans")
    print("=" * 60)
    
    test_ops = [
        ('matmul', 64),
        ('matmul', 512),
        ('matmul', 2048),
        ('attention_dense', 128),
        ('attention_dense', 512),
        ('attention_dense', 2048),
    ]
    
    for op, n in test_ops:
        plan = planner.plan(op, n)
        print(f"\n  {op} (n={n}):")
        print(f"    Substrate: {plan.substrate.value}")
        print(f"    Algorithm: {plan.algorithm}")
        print(f"    Est. time: {plan.estimated_time_ms:.2f}ms")
        print(f"    Memory: {plan.estimated_memory_mb:.1f}MB")
        print(f"    Notes: {plan.notes}")
    
    # Plan GLADIUS training
    print()
    planner.plan_training(
        model_params=6.9e6,
        batch_size=16,
        seq_len=512,
        d_model=192,
        n_layers=6,
        n_heads=6,
    )
