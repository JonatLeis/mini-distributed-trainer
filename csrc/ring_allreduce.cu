/*
 * Ring all-reduce, single-process multi-GPU over CUDA P2P.
 *
 * Ring beats naive reduce-to-rank-0 because no single link is the bottleneck:
 * every link moves the same 2*(N-1)/N * data, and that stays constant as N
 * grows. Great fit for NVLink / PCIe rings.
 *
 * Tensor split into N chunks, ring GPU0 -> GPU1 -> ... -> GPU0:
 *   Phase 1, reduce-scatter (N-1 steps): each GPU keeps accumulating one chunk
 *     until GPU i owns chunk (i+1)%N fully reduced.
 *   Phase 2, all-gather (N-1 steps): pass those finished chunks around the ring
 *     until everyone has the whole reduced tensor.
 *
 * Same thing NCCL does, minus the NVLink pipelining. Kept deliberately dumb
 * (synchronous steps) so the algorithm is readable.
 */

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include <stdexcept>

// elementwise add, for the reduce-scatter accumulation

__global__ void add_inplace_kernel(float* __restrict__ dst,
                                   const float* __restrict__ src,
                                   int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// P2P setup: let every GPU pair reach each other's memory

static void enable_peer_access(int n_gpus)
{
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        for (int j = 0; j < n_gpus; j++) {
            if (i == j) continue;
            int can;
            cudaDeviceCanAccessPeer(&can, i, j);
            if (can) {
                // ignore the error if P2P is already on
                cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
                    throw std::runtime_error("cudaDeviceEnablePeerAccess failed");
            }
        }
    }
}

// Ring all-reduce, float32, in-place.
// device_ptrs[i] must live on GPU i; n_elements = floats per tensor.
static void ring_allreduce_impl(float** device_ptrs, int n_gpus, int n_elements)
{
    // even split, last chunk may be smaller
    int chunk = (n_elements + n_gpus - 1) / n_gpus;

    // one scratch recv buffer per GPU for the incoming chunk
    std::vector<float*> recv_buf(n_gpus, nullptr);
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        cudaMalloc(&recv_buf[i], (size_t)chunk * sizeof(float));
    }

    // one stream per GPU for parallel non-blocking transfers
    std::vector<cudaStream_t> streams(n_gpus);
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        cudaStreamCreate(&streams[i]);
    }

    auto sync_all = [&]() {
        for (int i = 0; i < n_gpus; i++) {
            cudaSetDevice(i);
            cudaStreamSynchronize(streams[i]);
        }
    };

    // Phase 1: reduce-scatter. Step s (0..N-2): GPU i sends chunk (i-s+N)%N to
    // its right neighbor, receives one from the left, and adds it in.
    for (int step = 0; step < n_gpus - 1; step++) {
        for (int i = 0; i < n_gpus; i++) {
            int src_gpu    = (i - 1 + n_gpus) % n_gpus;
            int chunk_idx  = (i - step - 1 + n_gpus) % n_gpus;
            int offset     = chunk_idx * chunk;
            int this_chunk = std::min(chunk, n_elements - offset);
            if (this_chunk <= 0) continue;

            // pull the chunk from the left neighbor into scratch
            cudaSetDevice(i);
            cudaMemcpyPeerAsync(
                recv_buf[i], i,
                device_ptrs[src_gpu] + offset, src_gpu,
                (size_t)this_chunk * sizeof(float),
                streams[i]
            );
        }
        sync_all();

        // dst_chunk += recv_chunk
        for (int i = 0; i < n_gpus; i++) {
            int chunk_idx  = (i - step - 1 + n_gpus) % n_gpus;
            int offset     = chunk_idx * chunk;
            int this_chunk = std::min(chunk, n_elements - offset);
            if (this_chunk <= 0) continue;

            cudaSetDevice(i);
            int blocks = (this_chunk + 255) / 256;
            add_inplace_kernel<<<blocks, 256, 0, streams[i]>>>(
                device_ptrs[i] + offset, recv_buf[i], this_chunk
            );
        }
        sync_all();
    }

    // Phase 2: all-gather. GPU i now owns the finished chunk (i+1)%N; step s
    // (0..N-2) forwards chunk (i+1-s+N)%N to the right neighbor. Just copies,
    // no accumulation.
    for (int step = 0; step < n_gpus - 1; step++) {
        for (int i = 0; i < n_gpus; i++) {
            int dst_gpu    = (i + 1) % n_gpus;
            int chunk_idx  = (i + 1 - step + n_gpus) % n_gpus;
            int offset     = chunk_idx * chunk;
            int this_chunk = std::min(chunk, n_elements - offset);
            if (this_chunk <= 0) continue;

            // write straight into the right neighbor's buffer over P2P
            cudaSetDevice(i);
            cudaMemcpyPeerAsync(
                device_ptrs[dst_gpu] + offset, dst_gpu,
                device_ptrs[i]       + offset, i,
                (size_t)this_chunk * sizeof(float),
                streams[i]
            );
        }
        sync_all();
    }

    // cleanup
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        cudaFree(recv_buf[i]);
        cudaStreamDestroy(streams[i]);
    }
}

// python entry point: one tensor per GPU

void ring_allreduce(std::vector<torch::Tensor>& tensors)
{
    int n_gpus = (int)tensors.size();
    TORCH_CHECK(n_gpus >= 2, "ring_allreduce: need at least 2 tensors");

    int n_elements = tensors[0].numel();
    for (int i = 0; i < n_gpus; i++) {
        TORCH_CHECK(tensors[i].is_cuda(),         "tensor ", i, " is not on CUDA");
        TORCH_CHECK(tensors[i].is_contiguous(),   "tensor ", i, " is not contiguous");
        TORCH_CHECK(tensors[i].scalar_type() == at::kFloat, "only float32 supported");
        TORCH_CHECK(tensors[i].numel() == n_elements, "all tensors must have same size");
        // tensor i has to sit on GPU i
        TORCH_CHECK(tensors[i].get_device() == i,
                    "tensor ", i, " must be on cuda:", i);
    }

    enable_peer_access(n_gpus);

    std::vector<float*> ptrs(n_gpus);
    for (int i = 0; i < n_gpus; i++)
        ptrs[i] = tensors[i].data_ptr<float>();

    ring_allreduce_impl(ptrs.data(), n_gpus, n_elements);
}
