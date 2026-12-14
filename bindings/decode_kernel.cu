// KV-cache decoding for ONE new query per (batch, head): split the cached keys
// across thread blocks (FlashDecoding idea), then merge the partial results.
// Q = [B*H][64] (H query heads). Cache layout: K, V = [B*Hkv][N][64] float32, lengths[b] = valid
// cached tokens. Grouped-query attention: query head h reads K/V head h / (H/Hkv); Hkv == H is ordinary MHA.
#include <cuda_runtime.h>
#include <cmath>

constexpr int D = 64;
constexpr int TH = 128;     // threads per block
constexpr int TILE = 256;   // keys scored at once inside a block (shared memory)

__device__ float block_max(float v, float* red) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  return r;
}
__device__ float block_sum(float v, float* red) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0] + red[1] + red[2] + red[3];
  __syncthreads();
  return r;
}

// grid = (splits, B*H). Block (split, bh) handles keys [split*chunk, (split+1)*chunk).
__global__ void decode_partial(const float* Q, const float* K, const float* V,
                               const int* lengths, float* pm, float* pl, float* po,
                               int H, int Hkv, int N, int chunk, int S) {
  __shared__ float qs[D], sc[TILE], red[4], comb[D];
  const int tid = threadIdx.x, split = blockIdx.x, bh = blockIdx.y;
  const int b = bh / H, h = bh % H;
  const int L = lengths[b];
  const int start = split * chunk;
  const int end = min(L, start + chunk);
  const int kvh = h / (H / Hkv);                     // K/V head shared by this query head
  const size_t kv = ((size_t)b * Hkv + kvh) * N * D;
  if (tid < D) qs[tid] = Q[(size_t)bh * D + tid];
  __syncthreads();

  const int c = tid & 63, part = tid >> 6;   // output dim and half of the keys
  const float scale = 0.125f;                // 1/sqrt(64)
  float m = -INFINITY, l = 0.0f, acc = 0.0f;

  for (int t0 = start; t0 < end; t0 += TILE) {
    const int len = min(TILE, end - t0);
    float lm = -INFINITY;
    for (int j = tid; j < len; j += TH) {            // one key per thread
      const float* kr = K + kv + (size_t)(t0 + j) * D;
      float dot = 0.0f;
      for (int d = 0; d < D; ++d) dot += qs[d] * kr[d];
      dot *= scale;
      sc[j] = dot;
      lm = fmaxf(lm, dot);
    }
    const float mNew = fmaxf(m, block_max(lm, red)); // also makes sc visible
    const float alpha = expf(m - mNew);              // 0 on the first tile
    float ls = 0.0f;
    for (int j = tid; j < len; j += TH) {
      const float p = expf(sc[j] - mNew);
      sc[j] = p;
      ls += p;
    }
    l = l * alpha + block_sum(ls, red);              // also makes p visible
    m = mNew;
    acc *= alpha;
    for (int j = part; j < len; j += 2)              // two halves of the keys
      acc += sc[j] * V[kv + (size_t)(t0 + j) * D + c];
    __syncthreads();                                 // sc is reused by the next tile
  }
  if (part == 1) comb[c] = acc;
  __syncthreads();
  if (part == 0) po[((size_t)bh * S + split) * D + c] = acc + comb[c];
  if (tid == 0) { pm[(size_t)bh * S + split] = m; pl[(size_t)bh * S + split] = l; }
}

// grid = B*H, block = 64. Combine splits with their maxima and sums.
__global__ void decode_merge(const float* pm, const float* pl, const float* po,
                             float* out, int S) {
  const int bh = blockIdx.x, c = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(size_t)bh * S + s]);
  float l = 0.0f, o = 0.0f;
  if (M != -INFINITY) {                              // M = -inf means an empty cache
    for (int s = 0; s < S; ++s) {
      const float w = expf(pm[(size_t)bh * S + s] - M);   // 0 for empty splits
      l += w * pl[(size_t)bh * S + s];
      o += w * po[((size_t)bh * S + s) * D + c];
    }
  }
  out[(size_t)bh * D + c] = (l > 0.0f) ? o / l : 0.0f;
}

int decode_splits(int N, int chunk) { return (N + chunk - 1) / chunk; }

cudaError_t decode_launch(const float* Q, const float* K, const float* V,
                          const int* lengths, float* pm, float* pl, float* po,
                          float* out, int B, int H, int Hkv, int N, int chunk,
                          cudaStream_t stream) {
  const int S = decode_splits(N, chunk);
  decode_partial<<<dim3(S, B * H), TH, 0, stream>>>(Q, K, V, lengths, pm, pl, po,
                                                    H, Hkv, N, chunk, S);
  decode_merge<<<B * H, D, 0, stream>>>(pm, pl, po, out, S);
  return cudaGetLastError();
}
