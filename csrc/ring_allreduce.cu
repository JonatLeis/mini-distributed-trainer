/*
 * Ring All-Reduce — single-process, multi-GPU (CUDA P2P)
 *
 * Warum Ring statt naivem Reduce-to-rank-0?
 *
 *   Naiv:  Rank 0 empfängt N-1 Tensoren → Rank-0-Link ist Bottleneck.
 *          Kommunikationsvolumen = 2*(N-1)/N * data  (wächst mit N)
 *
 *   Ring:  Jede Verbindung trägt gleich viel Last.
 *          Kommunikationsvolumen = 2*(N-1)/N * data  (UNABHÄNGIG von N!)
 *          → Optimal für NVLink / PCIe-Ringe.
 *
 * Ablauf (N GPUs, Tensor aufgeteilt in N Chunks):
 *
 *   GPU 0 ──→ GPU 1 ──→ GPU 2 ──→ GPU 3
 *    ↑                              │
 *    └──────────────────────────────┘
 *
 *   Phase 1 — Reduce-Scatter (N-1 Schritte):
 *     Jede GPU akkumuliert einen fremden Chunk über mehrere Runden.
 *     Am Ende: GPU i hat Chunk (i+1)%N vollständig reduziert.
 *
 *   Phase 2 — All-Gather (N-1 Schritte):
 *     Jede GPU verteilt ihren fertig reduzierten Chunk im Ring.
 *     Am Ende: alle GPUs haben den vollständig reduzierten Tensor.
 *
 * Diese Datei implementiert den Algorithmus mit CUDA Peer-to-Peer Speicherzugriff.
 * NCCL macht exakt dasselbe — optimiert mit Pipelining über NVLink.
 * Diese Implementierung ist bewusst einfach (synchrone Schritte) für Verständlichkeit.
 */

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Kernel: elementweise Addition (für Reduce-Scatter Akkumulation)
// ---------------------------------------------------------------------------

__global__ void add_inplace_kernel(float* __restrict__ dst,
                                   const float* __restrict__ src,
                                   int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ---------------------------------------------------------------------------
// P2P-Setup: alle GPU-Paare gegenseitig zugänglich machen
// ---------------------------------------------------------------------------

static void enable_peer_access(int n_gpus)
{
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        for (int j = 0; j < n_gpus; j++) {
            if (i == j) continue;
            int can;
            cudaDeviceCanAccessPeer(&can, i, j);
            if (can) {
                // Ignoriere Fehler falls P2P bereits aktiv
                cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
                    throw std::runtime_error("cudaDeviceEnablePeerAccess failed");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Ring All-Reduce (float32, in-place)
//
// device_ptrs[i] muss auf GPU i allokiert sein.
// n_elements: Anzahl floats pro Tensor.
// ---------------------------------------------------------------------------

static void ring_allreduce_impl(float** device_ptrs, int n_gpus, int n_elements)
{
    // Chunk-Größe: gleichmäßig aufteilen (letzter Chunk kann kleiner sein)
    int chunk = (n_elements + n_gpus - 1) / n_gpus;

    // Ein temporärer Empfangspuffer pro GPU (für akkumulierten Eingang)
    std::vector<float*> recv_buf(n_gpus, nullptr);
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        cudaMalloc(&recv_buf[i], (size_t)chunk * sizeof(float));
    }

    // Ein CUDA-Stream pro GPU (parallele, nicht-blockierende Transfers)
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

    // -----------------------------------------------------------------------
    // Phase 1: Reduce-Scatter
    //
    // Schritt s (s = 0 … N-2):
    //   GPU i  sendet  Chunk (i - s + N) % N  →  GPU (i+1) % N
    //   GPU i  empfängt Chunk (i - s - 1 + N) % N  von GPU (i-1) % N
    //   GPU i  akkumuliert: device_ptrs[i][empfangener Chunk] += recv_buf[i]
    // -----------------------------------------------------------------------
    for (int step = 0; step < n_gpus - 1; step++) {
        for (int i = 0; i < n_gpus; i++) {
            int src_gpu    = (i - 1 + n_gpus) % n_gpus;
            int chunk_idx  = (i - step - 1 + n_gpus) % n_gpus;
            int offset     = chunk_idx * chunk;
            int this_chunk = std::min(chunk, n_elements - offset);
            if (this_chunk <= 0) continue;

            // Empfange Chunk von linkem Nachbarn in temporären Puffer
            cudaSetDevice(i);
            cudaMemcpyPeerAsync(
                recv_buf[i], i,
                device_ptrs[src_gpu] + offset, src_gpu,
                (size_t)this_chunk * sizeof(float),
                streams[i]
            );
        }
        sync_all();

        // Akkumuliere: dst_chunk += recv_chunk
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

    // -----------------------------------------------------------------------
    // Phase 2: All-Gather
    //
    // Nach Phase 1 besitzt GPU i den vollständig reduzierten Chunk (i+1)%N.
    //
    // Schritt s (s = 0 … N-2):
    //   GPU i  sendet  Chunk (i + 1 - s + N) % N  →  GPU (i+1) % N
    //   (kein Akkumulieren nötig — einfaches Kopieren)
    // -----------------------------------------------------------------------
    for (int step = 0; step < n_gpus - 1; step++) {
        for (int i = 0; i < n_gpus; i++) {
            int dst_gpu    = (i + 1) % n_gpus;
            int chunk_idx  = (i + 1 - step + n_gpus) % n_gpus;
            int offset     = chunk_idx * chunk;
            int this_chunk = std::min(chunk, n_elements - offset);
            if (this_chunk <= 0) continue;

            // Direkt in den Zielpuffer des rechten Nachbarn schreiben (P2P)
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

    // Cleanup
    for (int i = 0; i < n_gpus; i++) {
        cudaSetDevice(i);
        cudaFree(recv_buf[i]);
        cudaStreamDestroy(streams[i]);
    }
}

// ---------------------------------------------------------------------------
// Python-Interface: nimmt List[torch.Tensor], eine pro GPU
// ---------------------------------------------------------------------------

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
        // Prüfe ob tensor[i] auf GPU i liegt
        TORCH_CHECK(tensors[i].get_device() == i,
                    "tensor ", i, " must be on cuda:", i);
    }

    enable_peer_access(n_gpus);

    std::vector<float*> ptrs(n_gpus);
    for (int i = 0; i < n_gpus; i++)
        ptrs[i] = tensors[i].data_ptr<float>();

    ring_allreduce_impl(ptrs.data(), n_gpus, n_elements);
}
