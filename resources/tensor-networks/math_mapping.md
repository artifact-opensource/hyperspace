# Mathematical Mapping: Tensor Contractions to GPU Kernels

## 1. The Fundamental Operation: Tensor Contraction
A tensor contraction is a generalization of the matrix product. Given two tensors $A$ and $B$, contracting over index $k$ is defined as:
$$C_{i,j} = \sum_{k} A_{i,k} B_{k,j}$$
In high-dimensional tensor networks, we contract multiple indices. For example, contracting a 4th-order tensor $T$ with a 3rd-order tensor $S$ over indices $m$ and $n$:
$$R_{i,j,l} = \sum_{m,n} T_{i,m,n,j} S_{m,n,l}$$

## 2. Mapping to GPU Kernels (GEMM)
GPUs are optimized for **GEMM (General Matrix Multiply)**. To execute a tensor contraction on a GPU, we use a process called **Reshaping and Permuting**.

### The Mapping Pipeline:
1. **Permutation (Transpose):** Move the indices to be contracted to the end of tensor $A$ and the beginning of tensor $B$.
   - $A_{i,m,n,j} \rightarrow A'_{i,j, (m,n)}$
   - $S_{m,n,l} \rightarrow S'_{(m,n), l}$
2. **Reshaping (Flattening):** Collapse the contracted indices into a single "super-index."
   - $A'$ becomes a matrix of size $(i \times j) \times (m \times n)$
   - $S'$ becomes a matrix of size $(m \times n) \times l$
3. **Execution (cuBLAS/cuTENSOR):** Perform a standard matrix multiplication:
   - $R' = A' \times S'$
4. **Inverse Reshape:** Expand the resulting matrix $R'$ back into the target tensor shape $R_{i,j,l}$.

## 3. Complexity and GPU Resource Mapping

| Tensor Op | GPU Kernel | Hardware Unit | Complexity |
|-----------|-------------|---------------|-------------|
| Contraction | GEMM / cuTENSOR | Tensor Cores | $O(N^3)$ |
| SVD / QR | cuSOLVER | CUDA Cores | $O(min(mn^2, m^2n))$ |
| Permute | Memory Copy / Shuffle | L2 Cache / Shared Mem | $O(Total Elements)$ |

## 4. Optimization Strategies for RTX GPUs
- **Tiling:** Breaking large tensors into tiles that fit into **Shared Memory** to minimize global memory access.
- **Half-Precision (FP16):** Utilizing Tensor Cores for $2\times$ to $8\times$ throughput increase with minimal loss in simulation fidelity for many TN applications.
- **Index Reordering:** Choosing the contraction sequence (the "contraction path") to minimize the size of intermediate tensors.
