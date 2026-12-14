// PyTorch binding. Inputs: [B, H, N, 64] float32 CUDA tensors.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t attn_launch(const float* Q, const float* K, const float* V, float* O,
                        const int* lengths, int B, int H, int N, int causal,
                        cudaStream_t stream);

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                      torch::Tensor lengths, bool causal) {
  TORCH_CHECK(q.dim() == 4 && q.size(3) == 64, "q must be [B, H, N, 64]");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v shapes must match");
  for (const auto& t : {q, k, v}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, "need float32 CUDA tensors");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2);
  TORCH_CHECK(B > 0 && H > 0 && N > 0, "empty input");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B &&
              lengths.scalar_type() == torch::kInt32, "lengths must be int32 [B]");
  TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N,
              "lengths must be between 0 and N");

  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
  auto len = lengths.to(q.device()).contiguous();
  auto out = torch::empty_like(qc);
  const cudaError_t err = attn_launch(
      qc.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(),
      out.data_ptr<float>(), len.data_ptr<int>(), (int)B, (int)H, (int)N,
      causal ? 1 : 0, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "Tiled attention (forward only)");
}
