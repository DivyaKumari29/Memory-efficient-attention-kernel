// PyTorch binding for KV-cache decoding.
// q: [B, H, 1, 64], k and v: [B, Hkv, N, 64] (the cache, N = capacity), float32 CUDA.
// H must be a multiple of Hkv (grouped-query attention); Hkv == H is ordinary attention.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t decode_launch(const float* Q, const float* K, const float* V,
                          const int* lengths, float* pm, float* pl, float* po,
                          float* out, int B, int H, int Hkv, int N, int chunk,
                          cudaStream_t stream);

torch::Tensor decode(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                     torch::Tensor lengths, int64_t chunk) {
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 64, "q must be [B, H, 1, 64]");
  TORCH_CHECK(k.dim() == 4 && k.size(0) == q.size(0) && k.size(3) == 64 &&
              v.sizes() == k.sizes(), "k, v must be [B, Hkv, N, 64]");
  TORCH_CHECK(k.size(1) > 0 && q.size(1) % k.size(1) == 0,
              "query heads must be a multiple of key/value heads");
  for (const auto& t : {q, k, v}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, "need float32 CUDA tensors");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), Hkv = k.size(1), N = k.size(2);
  TORCH_CHECK(N > 0 && chunk > 0, "need N > 0 and chunk > 0");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B &&
              lengths.scalar_type() == torch::kInt32, "lengths must be int32 [B]");
  TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N,
              "lengths must be between 0 and N");

  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
  auto len = lengths.to(q.device()).contiguous();
  const int64_t S = (N + chunk - 1) / chunk;
  auto opts = qc.options();
  auto pm = torch::empty({B * H, S}, opts);
  auto pl = torch::empty({B * H, S}, opts);
  auto po = torch::empty({B * H, S, 64}, opts);
  auto out = torch::empty_like(qc);
  const cudaError_t err = decode_launch(
      qc.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(),
      len.data_ptr<int>(), pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), out.data_ptr<float>(), (int)B, (int)H, (int)Hkv,
      (int)N, (int)chunk, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &decode, "Split-sequence KV-cache decoding (one query per head)");
}
