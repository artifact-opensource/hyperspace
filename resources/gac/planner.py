"""
GPU as Code — Execution Synthesis Layer
ACA Planner: maps computational intent to optimal substrate.

This is the brain of GaC — it decides whether an operation runs on
CPU, GPU, or distributed, based on available resources and operation
characteristics.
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
    
    def __init__(self):
        self.substrates: Dict[str, SubstrateProfile] = {}
        self.history: List[Dict] = []
        self._detect_substrates()
    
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
    
    def plan(self, op_name: str, n: int, d: int = 64) -> ExecutionPlan:
        """
        Plan the execution of an operation.
        
        Decision logic:
        1. If operation fits in GPU VRAM and is data-parallel → CUDA
        2. If operation is algorithmically reducible → use reduced algorithm on best substrate
        3. If operation exceeds single-node memory → DISTRIBUTED
        4. Default → CPU with algorithmic optimization
        """
        op = self.profile_operation(op_name, n, d)
        memory_mb = op.memory_bytes / 1e6
        
        # Check if we have CUDA
        has_cuda = 'cuda' in self.substrates
        cuda_mem_mb = self.substrates['cuda'].memory_gb * 1024 if has_cuda else 0
        
        # Decision tree
        if op_name == 'matmul':
            if n <= 64:
                # Small — just use BLAS, overhead of anything else isn't worth it
                return ExecutionPlan(
                    operation=op_name,
                    substrate=Substrate.CPU,
                    estimated_time_ms=0.1,
                    estimated_memory_mb=memory_mb,
                    algorithm='blas',
                    notes='Small matrix — BLAS optimal'
                )
            elif n >= 2048 and not has_cuda:
                # Large on CPU — Strassen's algorithmic advantage kicks in
                return ExecutionPlan(
                    operation=op_name,
                    substrate=Substrate.CPU,
                    estimated_time_ms=n**2.807 / 1e7,  # rough estimate
                    estimated_memory_mb=memory_mb * 2,  # Strassen needs temp buffers
                    algorithm='strassen',
                    notes=f'O(n^2.807) beats O(n³) at n={n}'
                )
            elif has_cuda and memory_mb < cuda_mem_mb * 0.8:
                # Estimate ~5 TFLOPS for RTX 2050 FP32
                est_tflops = 5.0 if self.substrates['cuda'].flops_fp32 == 0 else self.substrates['cuda'].flops_fp32 / 1000
                return ExecutionPlan(
                    operation=op_name,
                    substrate=Substrate.CUDA,
                    estimated_time_ms=op.flops / (est_tflops * 1e9),
                    estimated_memory_mb=memory_mb,
                    algorithm='cublas',
                    notes='Fits in VRAM — CUDA optimal'
                )
            else:
                return ExecutionPlan(
                    operation=op_name,
                    substrate=Substrate.CPU,
                    estimated_time_ms=n**3 / 1e8,
                    estimated_memory_mb=memory_mb,
                    algorithm='tiled',
                    notes='Cache-tiled for CPU'
                )
        
        elif op_name.startswith('attention'):
            # Attention: sparse is ALWAYS better above ~256 tokens
            if n > 256:
                substrate = Substrate.CUDA if has_cuda and memory_mb < cuda_mem_mb * 0.8 else Substrate.CPU
                return ExecutionPlan(
                    operation=op_name,
                    substrate=substrate,
                    estimated_time_ms=n * 4 * 32 * d / 1e7,
                    estimated_memory_mb=memory_mb * 0.3,  # sparse uses less memory
                    algorithm='block_sparse',
                    notes=f'Block-sparse O(n*k*bs) vs dense O(n²) — {n//32}x fewer blocks'
                )
            else:
                substrate = Substrate.CUDA if has_cuda else Substrate.CPU
                return ExecutionPlan(
                    operation=op_name,
                    substrate=substrate,
                    estimated_time_ms=n * n * d / 1e8,
                    estimated_memory_mb=memory_mb,
                    algorithm='flash_tiled',
                    notes='Short sequence — flash-style tiled attention'
                )
        
        # Default
        return ExecutionPlan(
            operation=op_name,
            substrate=Substrate.CUDA if has_cuda else Substrate.CPU,
            estimated_time_ms=op.flops / 1e8,
            estimated_memory_mb=memory_mb,
            algorithm='default',
        )
    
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
    
    def plan_training(self, model_params: int, batch_size: int, seq_len: int, d_model: int):
        """
        Plan a full training step — forward + backward.
        This is the 'Intent Layer': "Train this model."
        """
        plans = []
        
        # Forward pass operations
        n_layers = 6  # GLADIUS Seed
        for layer in range(n_layers):
            # Attention
            attn_plan = self.plan('attention_dense', seq_len, d_model)
            plans.append(('attention', layer, attn_plan))
            
            # FFN (2 matmuls per layer)
            ffn_plan = self.plan('matmul', d_model)
            plans.append(('ffn', layer, ffn_plan))
        
        total_time = sum(p[2].estimated_time_ms for p in plans)
        total_memory = sum(p[2].estimated_memory_mb for p in plans)
        
        print(f"\nTraining Plan: {model_params/1e6:.1f}M params, batch={batch_size}, seq={seq_len}")
        print(f"  Total ops: {len(plans)}")
        print(f"  Est. time per step: {total_time:.1f}ms")
        print(f"  Est. memory: {total_memory:.1f}MB")
        print(f"  Substrates used: {set(p[2].substrate.value for p in plans)}")
        
        return plans


if __name__ == "__main__":
    planner = ACAPlanner()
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
        d_model=192
    )
