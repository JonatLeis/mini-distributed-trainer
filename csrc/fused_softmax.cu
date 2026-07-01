#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

// ---------------------------------------------------------------------------
// Fused Softmax — forward + backward in a single kernel launch each.
//
// Why "fused"? A naive softmax in PyTorch materialises intermediate tensors and
// makes several passes over HBM:
//   1. reduce max
//   2. exp(x - max)         (writes a temporary)
//   3. reduce sum
//   4. divide by sum
//
// Our forward kernel stages the row into SHARED MEMORY once, computes max / exp /
// sum / normalize entirely from shared memory, and writes the result once. That
// is a genuine 1 HBM read + 1 HBM write per row (the fast path below). Each CUDA
// block handles exactly one row of the (n_rows, n_cols) matrix; threads stride
// over columns and reduce through a small shared-memory scratch buffer.
//
// If a row is too large to fit in shared memory (n_cols + BLOCK_SIZE floats > the
// 48 KB default), we fall back to a global-memory kernel that re-reads the row.
// The host dispatcher in fused_softmax_forward() picks the path.
// ---------------------------------------------------------------------------

// --- Fast path: row cached in dynamic shared memory (1 HBM read + 1 HBM write) ---
template <int BLOCK_SIZE>
__global__ void softmax_forward_smem_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int n_cols)
{
    extern __shared__ float smem[];
    float* row    = smem;            // n_cols floats — the cached row
    float* reduce = smem + n_cols;   // BLOCK_SIZE floats — reduction scratch

    const int r   = blockIdx.x;
    const int tid = threadIdx.x;

    const float* row_in  = input  + (long)r * n_cols;
    float*       row_out = output + (long)r * n_cols;

    // --- the only HBM read: stage the row into shared memory ---
    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        row[col] = row_in[col];
    __syncthreads();

    // --- row max (numerical stability), reduced over the cached row ---
    float local_max = -INFINITY;
    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        local_max = fmaxf(local_max, row[col]);
    reduce[tid] = local_max;
    __syncthreads();
    for (int stride = BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        if (tid < stride)
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        __syncthreads();
    }
    const float row_max = reduce[0];
    __syncthreads();

    // --- exp(x - max) in place in shared memory + sum reduction ---
    float local_sum = 0.f;
    for (int col = tid; col < n_cols; col += BLOCK_SIZE) {
        float e  = expf(row[col] - row_max);
        row[col] = e;
        local_sum += e;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (int stride = BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        if (tid < stride)
            reduce[tid] += reduce[tid + stride];
        __syncthreads();
    }
    const float inv_sum = 1.f / reduce[0];

    // --- the only HBM write: normalized probabilities ---
    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        row_out[col] = row[col] * inv_sum;
}

// --- Fallback path: row does not fit in shared memory (re-reads from HBM) ---
template <int BLOCK_SIZE>
__global__ void softmax_forward_global_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    int n_cols)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float* row_in  = input  + (long)row * n_cols;
    float*       row_out = output + (long)row * n_cols;

    __shared__ float smem[BLOCK_SIZE];

    float local_max = -INFINITY;
    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        local_max = fmaxf(local_max, row_in[col]);

    smem[tid] = local_max;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        if (tid < stride)
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    const float row_max = smem[0];
    __syncthreads();

    float local_sum = 0.f;
    for (int col = tid; col < n_cols; col += BLOCK_SIZE) {
        float val = expf(row_in[col] - row_max);
        row_out[col] = val;   // store intermediate for the normalize pass
        local_sum += val;
    }

    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        if (tid < stride)
            smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    const float row_sum = smem[0];
    __syncthreads();

    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        row_out[col] = row_out[col] / row_sum;
}

// ---------------------------------------------------------------------------
// Backward:  grad_in_i = p_i * (grad_out_i - dot(grad_out, p))
// where p = softmax(x) saved from forward.
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE>
__global__ void softmax_backward_kernel(
    const float* __restrict__ output,    // saved forward output (probabilities)
    const float* __restrict__ grad_out,
    float*       __restrict__ grad_in,
    int n_cols)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float* row_p        = output   + (long)row * n_cols;
    const float* row_grad_out = grad_out + (long)row * n_cols;
    float*       row_grad_in  = grad_in  + (long)row * n_cols;

    __shared__ float smem[BLOCK_SIZE];

    // dot = sum_j (grad_out_j * p_j)
    float local_dot = 0.f;
    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        local_dot += row_grad_out[col] * row_p[col];

    smem[tid] = local_dot;
    __syncthreads();

    for (int stride = BLOCK_SIZE >> 1; stride >= 1; stride >>= 1) {
        if (tid < stride)
            smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    const float dot = smem[0];

    for (int col = tid; col < n_cols; col += BLOCK_SIZE)
        row_grad_in[col] = row_p[col] * (row_grad_out[col] - dot);
}

// ---------------------------------------------------------------------------
// C++ dispatch functions called from Python via pybind11
// ---------------------------------------------------------------------------

torch::Tensor fused_softmax_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(),  "fused_softmax: input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "fused_softmax: only float32 for now");

    input = input.contiguous();
    const int n_cols = input.size(-1);
    const int n_rows = input.numel() / n_cols;
    auto output = torch::empty_like(input);

    constexpr int BLOCK = 256;
    // Fast path needs (n_cols cached row + BLOCK reduction scratch) floats per
    // block. Cap at 48 KB (default max dynamic shared memory without opt-in);
    // larger rows fall back to the re-reading global-memory kernel.
    const size_t smem_bytes = (size_t)(n_cols + BLOCK) * sizeof(float);
    if (smem_bytes <= 48 * 1024) {
        softmax_forward_smem_kernel<BLOCK><<<n_rows, BLOCK, smem_bytes>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), n_cols);
    } else {
        softmax_forward_global_kernel<BLOCK><<<n_rows, BLOCK>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), n_cols);
    }

    return output;
}

torch::Tensor fused_softmax_backward(torch::Tensor output, torch::Tensor grad_output) {
    TORCH_CHECK(output.is_cuda() && grad_output.is_cuda());

    output      = output.contiguous();
    grad_output = grad_output.contiguous();

    const int n_cols = output.size(-1);
    const int n_rows = output.numel() / n_cols;
    auto grad_input = torch::empty_like(output);

    constexpr int BLOCK = 256;
    softmax_backward_kernel<BLOCK><<<n_rows, BLOCK>>>(
        output.data_ptr<float>(), grad_output.data_ptr<float>(),
        grad_input.data_ptr<float>(), n_cols);

    return grad_input;
}
