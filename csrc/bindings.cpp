#include <torch/extension.h>
#include <vector>

// Forward declarations (implemented in *.cu files)
torch::Tensor fused_softmax_forward(torch::Tensor input);
torch::Tensor fused_softmax_backward(torch::Tensor output, torch::Tensor grad_output);
void ring_allreduce(std::vector<torch::Tensor>& tensors);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Custom CUDA kernels for my_dist_training_framework";

    m.def("fused_softmax_forward",  &fused_softmax_forward,
          "Fused softmax forward — 3 HBM passes → 1 via shared memory (float32)");
    m.def("fused_softmax_backward", &fused_softmax_backward,
          "Fused softmax backward (float32)");

    m.def("ring_allreduce", &ring_allreduce,
          "Ring All-Reduce over List[Tensor] (one per GPU, float32, single-process).\n"
          "In-place: each tensor ends up with the sum across all GPUs.\n"
          "Implements Reduce-Scatter + All-Gather via CUDA P2P memory access.");
}
