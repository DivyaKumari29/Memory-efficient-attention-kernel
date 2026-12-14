// Real GPU forward attention (FP32): naive baseline vs tiled online softmax.
// Layout: Q,K,V,O are [H][N][D]; H = batch * heads.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int D = 64;    // head dimension
constexpr int BR = 128;  // query rows per block (one thread per row)
constexpr int BC = 32;   // key/value rows per tile
#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// ---------- Tiled, fused kernel ----------
__global__ void tiled_attention(const float* Q, const float* K, const float* V,
                                float* O, int N, int causal) {
  __shared__ float ks[BC][D], vs[BC][D];   // 16 KB
  const int tid = threadIdx.x;
  const size_t base = (size_t)blockIdx.y * N * D;
  const int row = blockIdx.x * BR + tid;
  const bool active = row < N;
  const float scale = 1.0f / sqrtf((float)D);

  float q[D], o[D], s[BC];
  float m = -INFINITY, l = 0.0f;
  for (int c = 0; c < D; ++c) {
    q[c] = active ? Q[base + (size_t)row * D + c] : 0.0f;
    o[c] = 0.0f;
  }
  const int lastRow = min(N, ((int)blockIdx.x + 1) * BR) - 1;
  const int keyEnd = causal ? lastRow + 1 : N;   // skip fully future tiles

  for (int k0 = 0; k0 < keyEnd; k0 += BC) {
    const int len = min(BC, N - k0);
    __syncthreads();                       // previous tile fully consumed
    for (int i = tid; i < len * D; i += BR) {
      ks[i / D][i % D] = K[base + (size_t)k0 * D + i];
      vs[i / D][i % D] = V[base + (size_t)k0 * D + i];
    }
    __syncthreads();                       // new tile ready
    if (!active) continue;                 // still takes part in barriers
    const int valid = causal ? min(len, row - k0 + 1) : len;
    if (valid <= 0) continue;

    float mNew = m;
    for (int j = 0; j < valid; ++j) {
      float dot = 0.0f;
      for (int c = 0; c < D; ++c) dot += q[c] * ks[j][c];
      s[j] = dot * scale;
      mNew = fmaxf(mNew, s[j]);
    }
    const float alpha = expf(m - mNew);    // 0 on the first tile
    l *= alpha;
    for (int c = 0; c < D; ++c) o[c] *= alpha;
    for (int j = 0; j < valid; ++j) {
      const float p = expf(s[j] - mNew);
      l += p;
      for (int c = 0; c < D; ++c) o[c] += p * vs[j][c];
    }
    m = mNew;
  }
  if (active)
    for (int c = 0; c < D; ++c) O[base + (size_t)row * D + c] = o[c] / l;
}

// ---------- Naive baseline: stores the full score matrix ----------
__global__ void naive_scores(const float* Q, const float* K, float* S, int N, int causal) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const int h = blockIdx.z;
  if (i >= N || j >= N) return;
  const size_t base = (size_t)h * N * D;
  float dot = 0.0f;
  for (int c = 0; c < D; ++c) dot += Q[base + (size_t)i * D + c] * K[base + (size_t)j * D + c];
  S[((size_t)h * N + i) * N + j] = (causal && j > i) ? -INFINITY : dot / sqrtf((float)D);
}

__global__ void naive_softmax(float* S, int N) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= N) return;
  float* x = S + ((size_t)blockIdx.y * N + row) * N;
  float mx = -INFINITY, sum = 0.0f;
  for (int j = 0; j < N; ++j) mx = fmaxf(mx, x[j]);
  for (int j = 0; j < N; ++j) { x[j] = expf(x[j] - mx); sum += x[j]; }
  for (int j = 0; j < N; ++j) x[j] /= sum;
}

__global__ void naive_output(const float* P, const float* V, float* O, int N) {
  const int c = threadIdx.x;               // one thread per output dimension
  const int row = blockIdx.x, h = blockIdx.y;
  const size_t base = (size_t)h * N * D;
  float acc = 0.0f;
  for (int j = 0; j < N; ++j)
    acc += P[((size_t)h * N + row) * N + j] * V[base + (size_t)j * D + c];
  O[base + (size_t)row * D + c] = acc;
}

static void run_tiled(const float* q, const float* k, const float* v, float* o,
                      int N, int H, int causal) {
  tiled_attention<<<dim3((N + BR - 1) / BR, H), BR>>>(q, k, v, o, N, causal);
}
static void run_naive(const float* q, const float* k, const float* v, float* o, float* S,
                      int N, int H, int causal) {
  naive_scores<<<dim3((N + 31) / 32, (N + 7) / 8, H), dim3(32, 8)>>>(q, k, S, N, causal);
  naive_softmax<<<dim3((N + 255) / 256, H), 256>>>(S, N);
  naive_output<<<dim3(N, H), D>>>(S, v, o, N);
}

// Median GPU time in ms, measured with CUDA events after warm-up.
template <class F> float time_ms(F run) {
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  for (int i = 0; i < 2; ++i) run();
  CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
  std::vector<float> t(7);
  for (float& ms : t) {
    CHECK(cudaEventRecord(a)); run(); CHECK(cudaEventRecord(b));
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(b));
    CHECK(cudaEventElapsedTime(&ms, a, b));
  }
  CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// Max absolute error against a double-precision CPU reference on sampled rows.
double max_error(const std::vector<float>& Q, const std::vector<float>& K,
                 const std::vector<float>& V, const std::vector<float>& O,
                 int N, int H, int causal) {
  double worst = 0.0;
  const int samples = std::min(N, 64);
  for (int h = 0; h < H; ++h)
    for (int t = 0; t < samples; ++t) {
      const int i = samples == 1 ? 0 : (int)((long long)t * (N - 1) / (samples - 1));
      const size_t base = (size_t)h * N * D;
      const int end = causal ? i + 1 : N;
      std::vector<double> s(end), out(D, 0.0);
      double mx = -INFINITY, sum = 0.0;
      for (int j = 0; j < end; ++j) {
        double dot = 0.0;
        for (int c = 0; c < D; ++c) dot += (double)Q[base + (size_t)i * D + c] * K[base + (size_t)j * D + c];
        s[j] = dot / std::sqrt((double)D);
        mx = std::max(mx, s[j]);
      }
      for (int j = 0; j < end; ++j) {
        const double p = std::exp(s[j] - mx);
        sum += p;
        for (int c = 0; c < D; ++c) out[c] += p * V[base + (size_t)j * D + c];
      }
      for (int c = 0; c < D; ++c) {
        const double err = std::fabs(out[c] / sum - O[base + (size_t)i * D + c]);
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
      }
    }
  return worst;
}

int main() {
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s\n", prop.name);
  const int H = 8;
  const int lengths[] = {1, 127, 129, 1024, 2048, 4096, 8192, 16384, 32768};
  bool ok = true;
  printf("N,causal,method,median_ms,score_matrix_MiB,max_abs_error\n");

  for (int N : lengths) for (int causal = 0; causal <= 1; ++causal) {
    const size_t n = (size_t)H * N * D, bytes = n * sizeof(float);
    std::vector<float> hq(n), hk(n), hv(n), ho(n);
    srand(1234);
    for (auto* x : {&hq, &hk, &hv})
      for (float& e : *x) e = 2.0f * rand() / (float)RAND_MAX - 1.0f;
    float *q, *k, *v, *o;
    CHECK(cudaMalloc(&q, bytes)); CHECK(cudaMalloc(&k, bytes));
    CHECK(cudaMalloc(&v, bytes)); CHECK(cudaMalloc(&o, bytes));
    CHECK(cudaMemcpy(q, hq.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(k, hk.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(v, hv.data(), bytes, cudaMemcpyHostToDevice));

    auto report = [&](const char* name, float ms, size_t extra) {
      CHECK(cudaMemcpy(ho.data(), o, bytes, cudaMemcpyDeviceToHost));
      const double err = max_error(hq, hk, hv, ho, N, H, causal);
      if (!(err < 1e-3)) ok = false;
      printf("%d,%d,%s,%.3f,%.1f,%.2e\n", N, causal, name, ms, extra / 1048576.0, err);
      fflush(stdout);
    };

    CHECK(cudaMemset(o, 0xFF, bytes));
    report("tiled", time_ms([&] { run_tiled(q, k, v, o, N, H, causal); }), 0);

    // Naive is capped at 8192 to keep run time and memory manageable.
    if (N <= 8192) {
      const size_t sBytes = (size_t)H * N * N * sizeof(float);
      float* S = nullptr;
      if (cudaMalloc(&S, sBytes) == cudaSuccess) {
        CHECK(cudaMemset(o, 0xFF, bytes));
        report("naive", time_ms([&] { run_naive(q, k, v, o, S, N, H, causal); }), sBytes);
        CHECK(cudaFree(S));
      } else {
        cudaGetLastError();
        printf("%d,%d,naive,OUT_OF_MEMORY,%.1f,-\n", N, causal, sBytes / 1048576.0);
      }
    }
    CHECK(cudaFree(q)); CHECK(cudaFree(k)); CHECK(cudaFree(v)); CHECK(cudaFree(o));
  }
  printf("%s\n", ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
  return ok ? 0 : 1;
}
