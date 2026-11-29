"""
GPU as Code — Calibrated Planner

Uses ACTUAL benchmark measurements to make routing decisions,
not theoretical estimates. Run calibration once per substrate,
then all routing decisions use real data.

Usage:
    from gac.calibrator import Calibrator
    
    cal = Calibrator()
    cal.calibrate()          # Run benchmarks, save results
    cal.save('calibration.json')
    
    # Later:
    cal = Calibrator.load('calibration.json')
    decision = cal.route('matmul', n=1024)
    # → {'substrate': 'cuda', 'algorithm': 'cublas', 'est_ms': 0.60}
"""

try:  # torch is only needed to RUN calibration; loading/routing from JSON works without it
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None
import time
import json
import math
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, asdict

NEVER_CROSS = 999999  # RoutingRule.size_threshold sentinel: the 'fast' path wins at every size


@dataclass
class BenchmarkResult:
    """Single benchmark measurement."""
    operation: str
    size: int
    substrate: str
    algorithm: str
    time_ms: float
    memory_mb: float = 0.0


@dataclass
class RoutingRule:
    """A learned routing rule: for this operation at this size, use this."""
    operation: str
    size_threshold: int  # Above this size, use the fast_substrate
    fast_substrate: str
    fast_algorithm: str
    slow_substrate: str
    slow_algorithm: str
    crossover_speedup: float  # How much faster the fast path is at threshold


class Calibrator:
    """
    Empirical calibration for GaC routing decisions.
    
    Instead of guessing which substrate is faster for a given operation,
    we MEASURE. Then we find the crossover points where one substrate
    beats another, and encode those as routing rules.
    """
    
    def __init__(self):
        self.results: List[BenchmarkResult] = []
        self.rules: Dict[str, RoutingRule] = {}
        self.has_cuda = torch is not None and torch.cuda.is_available()
        self.device_name = ""
        if self.has_cuda:
            self.device_name = torch.cuda.get_device_properties(0).name
    
    def calibrate(self, sizes: Optional[List[int]] = None, warmup: int = 5, runs: int = 20):
        """
        Run calibration benchmarks across all substrates.
        
        Measures: matmul, dense_attention, sparse_attention, flash_attention
        At sizes: 64, 128, 256, 512, 1024, 2048
        On substrates: cpu, cuda (if available)
        """
        if torch is None:
            raise RuntimeError("PyTorch is required to run calibration (loading a saved calibration does not need it)")
        if sizes is None:
            sizes = [64, 128, 256, 512, 1024, 2048]
        
        devices = ['cpu']
        if self.has_cuda:
            devices.append('cuda')
        
        print(f"Calibrating GaC routing on: {', '.join(devices)}")
        if self.has_cuda:
            print(f"GPU: {self.device_name}")
        print(f"Sizes: {sizes}")
        print(f"Warmup: {warmup}, Runs: {runs}")
        print()
        
        # MatMul calibration
        print("Calibrating matmul...")
        for n in sizes:
            for device in devices:
                t = self._bench_matmul(n, device, warmup, runs)
                self.results.append(BenchmarkResult(
                    operation='matmul', size=n, substrate=device,
                    algorithm='cublas' if device == 'cuda' else 'blas',
                    time_ms=t * 1000, memory_mb=n * n * 4 * 3 / 1e6
                ))
                print(f"  matmul {n}x{n} on {device}: {t*1000:.3f}ms")
        
        # Strassen (NumPy, CPU): measured so the planner never has to guess its crossover
        print("\nCalibrating Strassen (CPU)...")
        for n in [s_ for s_ in sizes if s_ >= 256]:
            t = self._bench_strassen(n)
            self.results.append(BenchmarkResult(
                operation='matmul_strassen', size=n, substrate='cpu',
                algorithm='strassen', time_ms=t * 1000, memory_mb=n * n * 4 * 3 / 1e6))
            print(f"  strassen {n}x{n} on cpu: {t*1000:.3f}ms")

        # Dense attention
        print("\nCalibrating dense attention...")
        for n in sizes:
            for device in devices:
                t = self._bench_dense_attn(n, device, warmup, runs)
                self.results.append(BenchmarkResult(
                    operation='attention_dense', size=n, substrate=device,
                    algorithm='dense', time_ms=t * 1000,
                    memory_mb=(3 * n * 64 + n * n) * 4 / 1e6
                ))
                print(f"  dense_attn {n} on {device}: {t*1000:.3f}ms")
        
        # Block-sparse attention
        print("\nCalibrating block-sparse attention...")
        for n in [s for s in sizes if s >= 128]:  # sparse needs minimum size
            for device in devices:
                t = self._bench_sparse_attn(n, device, warmup, runs)
                self.results.append(BenchmarkResult(
                    operation='attention_sparse', size=n, substrate=device,
                    algorithm='block_sparse', time_ms=t * 1000,
                    memory_mb=3 * n * 64 * 4 / 1e6
                ))
                print(f"  sparse_attn {n} on {device}: {t*1000:.3f}ms")
        
        # Flash-style attention
        print("\nCalibrating flash attention...")
        for n in sizes:
            for device in devices:
                t = self._bench_flash_attn(n, device, warmup, runs)
                self.results.append(BenchmarkResult(
                    operation='attention_flash', size=n, substrate=device,
                    algorithm='flash', time_ms=t * 1000,
                    memory_mb=3 * n * 64 * 4 / 1e6
                ))
                print(f"  flash_attn {n} on {device}: {t*1000:.3f}ms")
        
        # PyTorch's fused SDPA kernel: the path the runtime actually uses for 'flash'
        print("\nCalibrating torch SDPA attention...")
        for n in sizes:
            for device in devices:
                t = self._bench_sdpa_attn(n, device, warmup, runs)
                self.results.append(BenchmarkResult(
                    operation='attention_sdpa', size=n, substrate=device,
                    algorithm='sdpa', time_ms=t * 1000,
                    memory_mb=3 * n * 64 * 4 / 1e6
                ))
                print(f"  sdpa_attn {n} on {device}: {t*1000:.3f}ms")

        # Derive routing rules from measurements
        self._derive_rules()
        print(f"\nCalibration complete. {len(self.results)} measurements, {len(self.rules)} routing rules.")
    
    def _derive_rules(self):
        """Derive routing rules from benchmark measurements."""
        if not self.has_cuda:
            # CPU-only: sparse vs dense crossover
            self._find_crossover('attention', 'attention_dense', 'cpu', 'dense',
                                'attention_sparse', 'cpu', 'block_sparse')
            return
        
        # MatMul: CPU vs CUDA crossover
        self._find_crossover('matmul', 'matmul', 'cpu', 'blas',
                            'matmul', 'cuda', 'cublas')
        
        # Attention: find best strategy per size
        # Compare: dense-GPU vs sparse-CPU
        self._find_crossover('attention', 'attention_dense', 'cuda', 'dense',
                            'attention_sparse', 'cpu', 'block_sparse')
    
    def _find_crossover(self, rule_name: str,
                       op_a: str, sub_a: str, algo_a: str,
                       op_b: str, sub_b: str, algo_b: str):
        """Find the crossover point where B becomes faster than A."""
        times_a = {r.size: r.time_ms for r in self.results 
                   if r.operation == op_a and r.substrate == sub_a}
        times_b = {r.size: r.time_ms for r in self.results 
                   if r.operation == op_b and r.substrate == sub_b}
        
        common_sizes = sorted(set(times_a.keys()) & set(times_b.keys()))
        if not common_sizes:
            return
        
        # Find where B becomes faster
        crossover = common_sizes[0]
        for size in common_sizes:
            if times_b[size] < times_a[size]:
                crossover = size
                speedup = times_a[size] / times_b[size]
                self.rules[rule_name] = RoutingRule(
                    operation=rule_name,
                    size_threshold=size,
                    fast_substrate=sub_b,
                    fast_algorithm=algo_b,
                    slow_substrate=sub_a,
                    slow_algorithm=algo_a,
                    crossover_speedup=speedup,
                )
                break
        else:
            # A is always faster — record that
            self.rules[rule_name] = RoutingRule(
                operation=rule_name,
                size_threshold=999999,  # Never cross over
                fast_substrate=sub_a,
                fast_algorithm=algo_a,
                slow_substrate=sub_b,
                slow_algorithm=algo_b,
                crossover_speedup=1.0,
            )
    
    def route(self, operation: str, n: int) -> Dict:
        """
        Route an operation based on calibration data.
        
        Returns:
            {'substrate': str, 'algorithm': str, 'est_ms': float}
        """
        # Direct lookup from measurements
        best = None
        best_time = float('inf')
        
        for r in self.results:
            if r.size == n:
                # Check if this operation matches
                if operation == 'matmul' and r.operation in ('matmul', 'matmul_strassen'):
                    if r.time_ms < best_time:
                        best = r
                        best_time = r.time_ms
                elif operation == 'attention' and r.operation.startswith('attention'):
                    if r.time_ms < best_time:
                        best = r
                        best_time = r.time_ms
        
        if best:
            return {
                'substrate': best.substrate,
                'algorithm': best.algorithm,
                'est_ms': best.time_ms,
            }
        
        # Interpolate from nearest sizes
        if operation in self.rules:
            rule = self.rules[operation]
            # NEVER_CROSS means "fast_* wins everywhere" (it used to fall into the else branch,
            # i.e. it returned the SLOWER path for every size that was not measured exactly).
            if rule.size_threshold >= NEVER_CROSS or n >= rule.size_threshold:
                return {
                    'substrate': rule.fast_substrate,
                    'algorithm': rule.fast_algorithm,
                    'est_ms': -1,  # Unknown
                }
            else:
                return {
                    'substrate': rule.slow_substrate,
                    'algorithm': rule.slow_algorithm,
                    'est_ms': -1,
                }
        
        # Default
        return {
            'substrate': 'cuda' if self.has_cuda else 'cpu',
            'algorithm': 'default',
            'est_ms': -1,
        }
    
    def thresholds(self) -> Dict:
        """
        Switch points DERIVED FROM MEASUREMENTS (None = never switch / not measured).

          gpu_matmul_threshold        use CUDA for matmul when n >= this
          sparse_attention_threshold  use block-sparse attention when n >= this
          strassen_threshold          use Strassen on CPU when n >= this
          attention_default           the winning dense/flash path when sparse never wins
        """
        t: Dict = {'gpu_matmul_threshold': None, 'sparse_attention_threshold': None,
                   'sparse_attention_substrate': None, 'strassen_threshold': None,
                   'attention_default': None}
        r = self.rules.get('matmul')
        if r and r.fast_substrate == 'cuda' and r.size_threshold < NEVER_CROSS:
            t['gpu_matmul_threshold'] = r.size_threshold
        r = self.rules.get('attention')
        if r:
            if r.fast_algorithm == 'block_sparse' and r.size_threshold < NEVER_CROSS:
                t['sparse_attention_threshold'] = r.size_threshold
                t['sparse_attention_substrate'] = r.fast_substrate
            else:
                t['attention_default'] = {'substrate': r.fast_substrate, 'algorithm': r.fast_algorithm}
        blas = {x.size: x.time_ms for x in self.results if x.operation == 'matmul' and x.substrate == 'cpu'}
        stra = {x.size: x.time_ms for x in self.results if x.operation == 'matmul_strassen'}
        wins = sorted(n for n in stra if n in blas and stra[n] < blas[n])
        t['strassen_threshold'] = wins[0] if wins else None
        return t

    def save(self, path: str):
        """Save calibration to JSON."""
        data = {
            'device': self.device_name,
            'has_cuda': self.has_cuda,
            'results': [asdict(r) for r in self.results],
            'rules': {k: asdict(v) for k, v in self.rules.items()},
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Calibration saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Calibrator':
        """Load calibration from JSON."""
        cal = cls()
        with open(path) as f:
            data = json.load(f)
        cal.device_name = data['device']
        cal.has_cuda = bool(data.get('has_cuda', cal.has_cuda))
        cal.results = [BenchmarkResult(**r) for r in data['results']]
        cal.rules = {k: RoutingRule(**v) for k, v in data['rules'].items()}
        return cal
    
    def report(self) -> str:
        """Human-readable calibration report."""
        lines = [
            "=" * 70,
            f"GaC Calibration Report — {self.device_name or 'CPU-only'}",
            "=" * 70,
        ]
        
        # Group results by operation
        ops = {}
        for r in self.results:
            key = f"{r.operation}"
            if key not in ops:
                ops[key] = []
            ops[key].append(r)
        
        for op, results in sorted(ops.items()):
            lines.append(f"\n  {op}:")
            sizes = sorted(set(r.size for r in results))
            for size in sizes:
                entries = [r for r in results if r.size == size]
                parts = [f"{r.substrate}:{r.time_ms:.3f}ms" for r in sorted(entries, key=lambda x: x.time_ms)]
                winner = min(entries, key=lambda x: x.time_ms)
                lines.append(f"    n={size:>5}: {' | '.join(parts)} → {winner.substrate}")
        
        if self.rules:
            lines.extend(["", "  Routing Rules:"])
            for name, rule in self.rules.items():
                if rule.size_threshold >= NEVER_CROSS:
                    lines.append(f"    {name}: ALWAYS {rule.fast_substrate}/{rule.fast_algorithm} "
                               f"(no crossover to {rule.slow_substrate}/{rule.slow_algorithm} in the measured range)")
                else:
                    lines.append(f"    {name}: n<{rule.size_threshold} → {rule.slow_substrate}/{rule.slow_algorithm}"
                               f" | n≥{rule.size_threshold} → {rule.fast_substrate}/{rule.fast_algorithm}"
                               f" ({rule.crossover_speedup:.1f}x)")
        
        return "\n".join(lines)
    
    # ================================================================
    # Benchmark primitives
    # ================================================================
    
    def _bench_matmul(self, n, device, warmup=5, runs=20):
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
    
    def _bench_dense_attn(self, n, device, warmup=5, runs=20, d=64):
        Q = torch.randn(n, d, device=device)
        K = torch.randn(n, d, device=device)
        V = torch.randn(n, d, device=device)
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
    
    def _bench_sparse_attn(self, n, device, warmup=5, runs=20, d=64):
        Q = torch.randn(n, d, device=device)
        K = torch.randn(n, d, device=device)
        V = torch.randn(n, d, device=device)
        for _ in range(warmup):
            _ = self._sparse_attn_impl(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = self._sparse_attn_impl(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs
    
    def _bench_sdpa_attn(self, n, device, warmup=5, runs=20, d=64):
        Q = torch.randn(1, 1, n, d, device=device)
        K = torch.randn(1, 1, n, d, device=device)
        V = torch.randn(1, 1, n, d, device=device)
        for _ in range(warmup):
            _ = F.scaled_dot_product_attention(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = F.scaled_dot_product_attention(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs

    @staticmethod
    def _bench_strassen(n, runs=3, base=256):
        import numpy as np
        try:
            from .kernels import matmul_strassen
        except ImportError:
            from kernels import matmul_strassen
        A = np.random.rand(n, n).astype('float32')
        B = np.random.rand(n, n).astype('float32')
        matmul_strassen(A, B, base)
        t0 = time.perf_counter()
        for _ in range(runs):
            matmul_strassen(A, B, base)
        return (time.perf_counter() - t0) / runs

    def _bench_flash_attn(self, n, device, warmup=5, runs=20, d=64):
        Q = torch.randn(n, d, device=device)
        K = torch.randn(n, d, device=device)
        V = torch.randn(n, d, device=device)
        for _ in range(warmup):
            _ = self._flash_attn_impl(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = self._flash_attn_impl(Q, K, V)
        if device == 'cuda':
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs
    
    @staticmethod
    def _sparse_attn_impl(Q, K, V, block_size=32, top_k=4, d=64):
        seq_len = Q.shape[0]
        scale = d ** -0.5
        n_blocks = (seq_len + block_size - 1) // block_size
        
        Q_blocks = [Q[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
        K_blocks = [K[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
        V_blocks = [V[i*block_size:min((i+1)*block_size, seq_len)] for i in range(n_blocks)]
        
        Q_means = torch.stack([b.mean(0) for b in Q_blocks])
        K_means = torch.stack([b.mean(0) for b in K_blocks])
        block_scores = Q_means @ K_means.T * scale
        tk = min(top_k, n_blocks)
        _, top_idx = block_scores.topk(tk, dim=-1)
        top_idx = top_idx.tolist()   # one host sync, not one per block
        
        output = torch.zeros_like(Q)
        for qi in range(n_blocks):
            qs, qe = qi * block_size, min((qi+1) * block_size, seq_len)
            sel_K = torch.cat([K_blocks[ki] for ki in top_idx[qi]], dim=0)
            sel_V = torch.cat([V_blocks[ki] for ki in top_idx[qi]], dim=0)
            scores = Q[qs:qe] @ sel_K.T * scale
            output[qs:qe] = F.softmax(scores, dim=-1) @ sel_V
        return output
    
    @staticmethod
    def _flash_attn_impl(Q, K, V, block_size=64):
        seq_len, d = Q.shape
        scale = d ** -0.5
        output = torch.zeros_like(Q)
        row_max = torch.full((seq_len,), float('-inf'), device=Q.device)
        row_sum = torch.zeros(seq_len, device=Q.device)
        
        n_blocks = (seq_len + block_size - 1) // block_size
        for j in range(n_blocks):
            js, je = j * block_size, min((j+1) * block_size, seq_len)
            scores = Q @ K[js:je].T * scale
            bmax = scores.max(dim=-1).values
            new_max = torch.maximum(row_max, bmax)
            exp_diff = torch.exp(row_max - new_max)
            row_sum = row_sum * exp_diff
            output = output * exp_diff.unsqueeze(-1)
            exp_scores = torch.exp(scores - new_max.unsqueeze(-1))
            row_sum = row_sum + exp_scores.sum(dim=-1)
            output = output + exp_scores @ V[js:je]
            row_max = new_max
        
        return output / row_sum.unsqueeze(-1)


if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  GPU as Code — Empirical Calibration                           ║")
    print("║  'Measure, don't guess.'                                       ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    
    cal = Calibrator()
    cal.calibrate()
    print()
    print(cal.report())
    import sys
    cal.save(sys.argv[1] if len(sys.argv) > 1 else 'calibration.json')
    print("thresholds:", cal.thresholds())
