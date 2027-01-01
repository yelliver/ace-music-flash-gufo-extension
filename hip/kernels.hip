#include "hip/kernels.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace gufo::models::ace_music_flash::hip {
namespace {

constexpr unsigned kThreads = 256;
/// RDNA waves of 32 lanes, the compiler's default for gfx11.
constexpr unsigned kLanes = 32;
constexpr unsigned kWaves = kThreads / kLanes;

void RequireLaunch(const char* operation) {
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error("ACE Music " + std::string(operation) + ": " +
                             hipGetErrorString(status));
}

dim3 Blocks(std::size_t elements) {
  return dim3(static_cast<unsigned>((elements + kThreads - 1) / kThreads));
}
dim3 Count(std::size_t blocks) { return dim3(static_cast<unsigned>(blocks)); }

__device__ __forceinline__ std::size_t GlobalIndex() {
  return static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
}
__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + expf(-x));
}
__device__ __forceinline__ float Softplus(float x) {
  return fmaxf(x, 0.0F) + log1pf(expf(-fabsf(x)));
}
__device__ __forceinline__ float Load(const float* x, std::size_t i) {
  return x[i];
}
__device__ __forceinline__ float Load(const std::uint16_t* x, std::size_t i) {
  return __uint_as_float(static_cast<unsigned>(x[i]) << 16U);
}
/// The FP16 value behind a stored one; the conversion is exact in FP32.
__device__ __forceinline__ float LoadF16(std::uint16_t bits) {
  _Float16 half;
  __builtin_memcpy(&half, &bits, sizeof(half));
  return static_cast<float>(half);
}

__device__ __forceinline__ void Store(float value, float* y) { *y = value; }
struct ToBf16 {
  __device__ static std::uint16_t Apply(float x) {
    const unsigned bits = __float_as_uint(x);
    return static_cast<std::uint16_t>(
        (bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  }
};
struct ToF16 {
  __device__ static std::uint16_t Apply(float x) {
    constexpr float kLargest = 65504.0F;
    const _Float16 half =
        static_cast<_Float16>(fminf(fmaxf(x, -kLargest), kLargest));
    std::uint16_t bits = 0;
    __builtin_memcpy(&bits, &half, sizeof(bits));
    return bits;
  }
};
__device__ __forceinline__ void Store(float value, std::uint16_t* y) {
  *y = ToF16::Apply(value);
}

struct Sum {
  __device__ static float Apply(float a, float b) { return a + b; }
};
struct Maximum {
  __device__ static float Apply(float a, float b) { return fmaxf(a, b); }
};

/// One value per thread reduced over a block of `kWaves` waves. `scratch`
/// holds kWaves floats that nothing else uses.
template<typename Operation>
__device__ float BlockReduce(float value, float* scratch) {
  for (unsigned offset = kLanes / 2; offset > 0; offset /= 2)
    value = Operation::Apply(value, __shfl_xor(value, offset));
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = value;
  __syncthreads();
  value = scratch[0];
  for (unsigned wave = 1; wave < kWaves; ++wave)
    value = Operation::Apply(value, scratch[wave]);
  // The next reduction must not overwrite what a slower wave still reads.
  __syncthreads();
  return value;
}

__global__ void WidenKernel(const std::uint16_t* x, float* y,
                            std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] = Load(x, i);
}

template<typename Format>
__global__ void NarrowKernel(const float* x, std::uint16_t* y,
                             std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] = Format::Apply(x[i]);
}

/// As UnpackBits in packed.hpp.
__device__ __forceinline__ float UnpackValue(unsigned value, unsigned base) {
  const unsigned bits = ((value & 0x800U) << 20U) |
                        (((value & 0x7FFU) << 16U) + (base << 23U));
  return __uint_as_float((value & 0x780U) == 0 ? 0U : bits);
}

__global__ void UnpackKernel(PackedMatrix w, float* y) {
  const std::size_t i = GlobalIndex();
  if (i >= w.outputs * w.inputs)
    return;
  const std::uint32_t* part = w.words + i / 8 * 3;
  const unsigned bit = static_cast<unsigned>(i % 8) * 12;
  unsigned value = part[bit / 32] >> (bit % 32);
  if (bit % 32 > 20)
    value |= part[bit / 32 + 1] << (32 - bit % 32);
  y[i] = UnpackValue(value, w.bases[i / w.inputs]);
}

// One thread per row, after UnpackKernel.
__global__ void UnpackEscapesKernel(PackedMatrix w, float* y) {
  const std::size_t o = GlobalIndex();
  if (o >= w.outputs)
    return;
  for (unsigned e = w.starts[o]; e < w.starts[o + 1]; ++e)
    y[o * w.inputs + w.escapes[2 * e]] = __uint_as_float(w.escapes[2 * e + 1]);
}

// One wave per output: its lanes read 12 bytes of the weight row each, so a
// wave streams 384 contiguous bytes.
__global__ void GemvPackedKernel(PackedGroup group, const float* x,
                                 bool accumulate) {
  unsigned block = blockIdx.x;
  unsigned member = 0;
  while (block >= group.blocks[member])
    block -= group.blocks[member++];
  const PackedMatrix& w = group.w[member];
  const unsigned lane = threadIdx.x % kLanes;
  const std::size_t o =
      static_cast<std::size_t>(block) * kWaves + threadIdx.x / kLanes;
  if (o >= w.outputs)
    return;
  const std::uint32_t* row = w.words + o * (w.inputs / 8) * 3;
  const unsigned base = w.bases[o];
  float sum = 0.0F;
  for (std::size_t part = lane; part < w.inputs / 8; part += kLanes) {
    const unsigned a = row[3 * part];
    const unsigned b = row[3 * part + 1];
    const unsigned c = row[3 * part + 2];
    const float* source = x + 8 * part;
    sum += UnpackValue(a, base) * source[0];
    sum += UnpackValue(a >> 12U, base) * source[1];
    sum += UnpackValue((a >> 24U) | (b << 8U), base) * source[2];
    sum += UnpackValue(b >> 4U, base) * source[3];
    sum += UnpackValue(b >> 16U, base) * source[4];
    sum += UnpackValue((b >> 28U) | (c << 4U), base) * source[5];
    sum += UnpackValue(c >> 8U, base) * source[6];
    sum += UnpackValue(c >> 20U, base) * source[7];
  }
  const unsigned last = w.starts[o + 1];
  for (unsigned e = w.starts[o] + lane; e < last; e += kLanes)
    sum += __uint_as_float(w.escapes[2 * e + 1]) * x[w.escapes[2 * e]];
  for (unsigned offset = kLanes / 2; offset > 0; offset /= 2)
    sum += __shfl_xor(sum, offset);
  if (lane == 0) {
    float* y = group.y[member] + o;
    *y = accumulate ? *y + sum : sum;
  }
}

// One block per output.
template<typename T>
__global__ void GemvKernel(const T* w, const float* x, float* y,
                           std::size_t inputs, bool accumulate) {
  __shared__ float scratch[kWaves];
  const T* row = w + static_cast<std::size_t>(blockIdx.x) * inputs;
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < inputs; i += kThreads)
    sum += Load(row, i) * x[i];
  sum = BlockReduce<Sum>(sum, scratch);
  if (threadIdx.x == 0)
    y[blockIdx.x] = accumulate ? y[blockIdx.x] + sum : sum;
}

// One block per output. Every thread reads eight neighbouring weights with two
// wide loads, which costs a fraction of eight separate 16-bit ones.
__global__ void GemvGroupKernel(GemvGroup group, const float* x,
                                std::size_t inputs, bool accumulate) {
  __shared__ float scratch[kWaves];
  unsigned output = blockIdx.x;
  unsigned member = 0;
  while (output >= group.outputs[member])
    output -= group.outputs[member++];
  const auto* row = reinterpret_cast<const std::uint64_t*>(
      group.w[member] + static_cast<std::size_t>(output) * inputs);
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < inputs / 8; i += kThreads) {
    const std::uint64_t pair[2] = {row[2 * i], row[2 * i + 1]};
    const float* values = x + 8 * i;
    for (unsigned half = 0; half < 2; ++half)
      for (unsigned j = 0; j < 4; ++j)
        sum += __uint_as_float(
                   static_cast<unsigned>(pair[half] >> (16U * j)) << 16U) *
               values[4 * half + j];
  }
  sum = BlockReduce<Sum>(sum, scratch);
  if (threadIdx.x == 0) {
    float* y = group.y[member] + output;
    *y = accumulate ? *y + sum : sum;
  }
}

template<typename T>
__global__ void GatherKernel(const T* table, const std::int32_t* ids, float* y,
                             std::size_t count, std::size_t width) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] = Load(table, static_cast<std::size_t>(ids[i / width]) * width +
                           i % width);
}

__global__ void AddBiasKernel(float* y, const float* bias, std::size_t count,
                              std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] += bias[i % cols];
}

__global__ void AddKernel(float* y, const float* x, float scale,
                          std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] += scale * x[i];
}

/// The RMS norm of a row staged in `row`, whose squares add up to `square`
/// over this thread's columns: the factor of every value.
__device__ __forceinline__ float NormScale(float square, float* scratch,
                                           std::size_t cols, float eps) {
  return rsqrtf(
      BlockReduce<Sum>(square, scratch) / static_cast<float>(cols) + eps);
}

// One block per row in the norms. The row is staged in LDS, so `y` may be `x`.
__global__ void RmsNormKernel(const float* x, const float* gain, float* y,
                              std::size_t cols, float eps) {
  extern __shared__ float shared[];
  float* row = shared + kWaves;
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    row[c] = x[offset + c];
    square += row[c] * row[c];
  }
  const float scale = NormScale(square, shared, cols, eps);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    y[offset + c] = row[c] * scale * gain[c];
}

__global__ void AddRmsNormKernel(float* x, const float* h, const float* gain,
                                 float* y, std::size_t cols, float eps) {
  extern __shared__ float shared[];
  float* row = shared + kWaves;
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    row[c] = x[offset + c] + h[offset + c];
    x[offset + c] = row[c];
    square += row[c] * row[c];
  }
  const float scale = NormScale(square, shared, cols, eps);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    y[offset + c] = row[c] * scale * gain[c];
}

__global__ void RmsNormSiluKernel(float* y, const float* gain,
                                  const float* gate, std::size_t cols,
                                  float eps) {
  extern __shared__ float shared[];
  float* row = shared + kWaves;
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    row[c] = y[offset + c];
    square += row[c] * row[c];
  }
  const float scale = NormScale(square, shared, cols, eps);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    const float open = gate[offset + c];
    y[offset + c] = row[c] * scale * gain[c] * (open * Sigmoid(open));
  }
}

// One block per head.
__global__ void RmsNormRopeKernel(const float* x, std::size_t x_pitch,
                                  const float* gain, float* y,
                                  Ops::HeadShape shape, float eps) {
  extern __shared__ float shared[];
  float* row = shared + kWaves;
  const std::size_t head = blockIdx.x;
  const std::size_t half = shape.rotary / 2;
  float square = 0.0F;
  for (std::size_t c = threadIdx.x; c < shape.dim; c += kThreads) {
    row[c] = x[head * x_pitch + c];
    square += row[c] * row[c];
  }
  const float scale = NormScale(square, shared, shape.dim, eps);
  for (std::size_t c = threadIdx.x; c < shape.dim; c += kThreads) {
    const float value = row[c] * scale * gain[c];
    float* target = y + head * shape.dim + c;
    if (c >= shape.rotary) {
      *target = value;
      continue;
    }
    const std::size_t pair = c % half;
    const std::size_t other = c < half ? c + half : c - half;
    const float partner = row[other] * scale * gain[other];
    const float frequency = 1.0F / powf(shape.base, static_cast<float>(pair) /
                                                        static_cast<float>(half));
    const float angle =
        static_cast<float>(shape.first + head / shape.heads) * frequency;
    float sine = 0.0F;
    float cosine = 0.0F;
    sincosf(angle, &sine, &cosine);
    *target = c < half ? value * cosine - partner * sine
                       : value * cosine + partner * sine;
  }
}

__global__ void MulSiluKernel(float* y, const float* gate, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] *= gate[i] * Sigmoid(gate[i]);
}

__global__ void MulSigmoidKernel(float* y, const float* gate,
                                 std::size_t gate_pitch, std::size_t count,
                                 std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] *= Sigmoid(gate[i / cols * gate_pitch + i % cols]);
}

__global__ void SiluKernel(float* x, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    x[i] *= Sigmoid(x[i]);
}

__global__ void CopyColumnsKernel(const float* x, float* y, std::size_t count,
                                  std::size_t x_pitch, std::size_t y_pitch,
                                  std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i / cols * y_pitch + i % cols] = x[i / cols * x_pitch + i % cols];
}

__global__ void TransposeKernel(const float* x, float* y, std::size_t count,
                                std::size_t a, std::size_t b) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t block = i / (a * b) * (a * b);
  const std::size_t at = i - block;
  y[block + at % b * a + at / b] = x[i];
}

__global__ void ReverseRowsKernel(const float* x, float* y, std::size_t rows,
                                  std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < rows * cols)
    y[i] = x[(rows - 1 - i / cols) * cols + i % cols];
}

// One block per row.
__global__ void InjectKernel(const float* state, const float* decay,
                             const float* write, float* h, std::size_t cols,
                             float epsilon) {
  __shared__ float scratch[kWaves];
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  const float* s = state + offset;
  const float* w = write + offset;
  float along = 0.0F;
  if (epsilon > 0.0F) {
    float norm = 0.0F;
    for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
      along += s[c] * decay[c] * w[c];
      norm += w[c] * w[c];
    }
    along = BlockReduce<Sum>(along, scratch);
    along /= BlockReduce<Sum>(norm, scratch) + epsilon;
  }
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    h[offset + c] = s[c] * decay[c] - along * w[c] + w[c];
}

__global__ void ScaleColumnsKernel(const float* x, const float* scale, float* y,
                                   std::size_t count, std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] = x[i] * scale[i % cols];
}

__global__ void CausalConvKernel(const float* x, const float* w,
                                 const float* history, float* y,
                                 std::size_t count, std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t row = i / cols;
  const std::size_t col = i % cols;
  float sum = 0.0F;
  for (std::size_t k = 0; k < 4; ++k) {
    const std::size_t at = row + k;  // counted from three rows before `x`
    sum += w[col * 4 + k] *
           (at < 3 ? history[at * cols + col] : x[(at - 3) * cols + col]);
  }
  y[i] = sum * Sigmoid(sum);
}

// A single row: one thread per column convolves, then moves the history on.
__global__ void CausalConvRowKernel(const float* x, const float* w,
                                    float* history, float* y,
                                    std::size_t cols) {
  const std::size_t col = GlobalIndex();
  if (col >= cols)
    return;
  const float a = history[col];
  const float b = history[cols + col];
  const float c = history[2 * cols + col];
  const float d = x[col];
  const float* taps = w + 4 * col;
  const float sum =
      0.0F + taps[0] * a + taps[1] * b + taps[2] * c + taps[3] * d;
  y[col] = sum * Sigmoid(sum);
  history[col] = b;
  history[cols + col] = c;
  history[2 * cols + col] = d;
}

// One thread per column: the rows move forward, so in-place order is safe.
__global__ void ShiftHistoryKernel(const float* x, float* history,
                                   std::size_t rows, std::size_t cols) {
  const std::size_t col = GlobalIndex();
  if (col >= cols)
    return;
  for (std::size_t j = 0; j < 3; ++j) {
    const std::size_t at = rows + j;
    history[j * cols + col] =
        at < 3 ? history[at * cols + col] : x[(at - 3) * cols + col];
  }
}

constexpr unsigned kKeys = 128;
constexpr unsigned kKeyWaves = kKeys / kLanes;
constexpr unsigned kValues = 8;

/// Sums every `values[n]` over a block of kKeys threads.
template<unsigned N>
__device__ __forceinline__ void SumKeys(float (&values)[N],
                                        float (*scratch)[N]) {
  for (unsigned n = 0; n < N; ++n)
    for (unsigned offset = kLanes / 2; offset > 0; offset /= 2)
      values[n] += __shfl_xor(values[n], offset);
  if (threadIdx.x % kLanes == 0)
    for (unsigned n = 0; n < N; ++n)
      scratch[threadIdx.x / kLanes][n] = values[n];
  __syncthreads();
  for (unsigned n = 0; n < N; ++n) {
    values[n] = 0.0F;
    for (unsigned wave = 0; wave < kKeyWaves; ++wave)
      values[n] += scratch[wave][n];
  }
  __syncthreads();
}

// One block per row and head: the four factors of the recurrence that do not
// depend on the state — the reciprocals of the q and k norms, the decay's
// keep and the beta's gain. The recurrence reads them instead of reducing
// every row itself, which leaves two block sums on its critical path instead
// of three. The norm sums run in the same order as they did inside the
// recurrence and with the same expressions, so the values — and the audio —
// do not change.
__global__ void DeltaNormsKernel(const float* qkv, const float* beta,
                                 const float* decay, const float* rate,
                                 const float* bias, float* pre,
                                 std::size_t rows, std::size_t heads) {
  __shared__ float scratch[kKeyWaves][2];
  const std::size_t row = blockIdx.x / heads;
  const std::size_t head = blockIdx.x % heads;
  const std::size_t width = heads * kKeys;
  const unsigned key = threadIdx.x;
  const float* line = qkv + row * 3 * width + head * kKeys;
  float norms[2] = {line[key] * line[key],
                    line[width + key] * line[width + key]};
  SumKeys(norms, scratch);
  if (key == 0) {
    const float root = rsqrtf(static_cast<float>(kKeys));
    float* const out = pre + (row * heads + head) * 4;
    out[0] = rsqrtf(norms[0] + 1e-6F) * root;
    out[1] = rsqrtf(norms[1] + 1e-6F);
    out[2] =
        expf(-rate[head] * Softplus(decay[row * heads + head] + bias[head]));
    out[3] = Sigmoid(beta[row * heads + head]);
  }
}

// One block per head and group of value columns, one thread per key channel.
// The rows depend on each other, so each block walks them in order with its
// part of the state in registers. The row after the current one is fetched
// while the current row is reduced, so the loads hide behind the sums.
__global__ void DeltaRuleKernel(const float* qkv, const float* pre,
                                float* state, float* y, std::size_t rows,
                                std::size_t heads) {
  __shared__ float scratch[kKeyWaves][kValues];
  constexpr std::size_t kGroups = kKeys / kValues;
  const std::size_t head = blockIdx.x / kGroups;
  const std::size_t column = blockIdx.x % kGroups * kValues;
  const std::size_t width = heads * kKeys;
  const unsigned key = threadIdx.x;
  float* const stored = state + (head * kKeys + key) * kKeys + column;
  float s[kValues];
  for (unsigned j = 0; j < kValues; ++j)
    s[j] = stored[j];
  const float* const line = qkv + head * kKeys;
  const float* pre_row = pre + head * 4;
  float q = line[key];
  float k = line[width + key];
  float v[kValues];
  for (unsigned j = 0; j < kValues; ++j)
    v[j] = line[2 * width + column + j];
  float cur[4];
  for (unsigned i = 0; i < 4; ++i)
    cur[i] = pre_row[i];
  for (std::size_t row = 0; row < rows; ++row) {
    float next_q = q;
    float next_k = k;
    float next_v[kValues];
    float next[4];
    if (row + 1 < rows) {
      const float* nxt = line + (row + 1) * 3 * width;
      next_q = nxt[key];
      next_k = nxt[width + key];
      for (unsigned j = 0; j < kValues; ++j)
        next_v[j] = nxt[2 * width + column + j];
      const float* nxt_pre = pre_row + (row + 1) * heads * 4;
      for (unsigned i = 0; i < 4; ++i)
        next[i] = nxt_pre[i];
    }
    q *= cur[0];
    k *= cur[1];
    float sums[kValues];
    for (unsigned j = 0; j < kValues; ++j) {
      s[j] *= cur[2];
      sums[j] = k * s[j];
    }
    SumKeys(sums, scratch);
    for (unsigned j = 0; j < kValues; ++j) {
      s[j] += k * (cur[3] * (v[j] - sums[j]));
      sums[j] = q * s[j];
    }
    SumKeys(sums, scratch);
    if (key < kValues)
      y[row * width + head * kKeys + column + key] = sums[key];
    q = next_q;
    k = next_k;
    for (unsigned j = 0; j < kValues; ++j)
      v[j] = next_v[j];
    for (unsigned i = 0; i < 4; ++i)
      cur[i] = next[i];
  }
  for (unsigned j = 0; j < kValues; ++j)
    stored[j] = s[j];
}

// One block per query head. Each wave takes every eighth position and splits
// the head's dimensions over its lanes. LDS holds one score per position and
// one partial output per wave.
__global__ void RowAttentionKernel(const float* q, const float* keys,
                                      const float* values, float* y,
                                      std::size_t reach, std::size_t kv_heads,
                                      std::size_t group, std::size_t head_dim,
                                      float scale) {
  extern __shared__ float shared[];
  constexpr unsigned kMaxSteps = 384 / kLanes;
  float* partial = shared + kWaves;
  float* scores = partial + kWaves * head_dim;
  const std::size_t head = blockIdx.x;
  const std::size_t length = reach;
  const std::size_t pitch = kv_heads * head_dim;
  const std::size_t offset = head / group * head_dim;
  const unsigned lane = threadIdx.x % kLanes;
  const unsigned wave = threadIdx.x / kLanes;
  const unsigned steps = static_cast<unsigned>(head_dim) / kLanes;

  float query[kMaxSteps];
  for (unsigned s = 0; s < steps; ++s)
    query[s] = q[head * head_dim + s * kLanes + lane];
  float top = -INFINITY;
  for (std::size_t j = wave; j < length; j += kWaves) {
    const float* key = keys + j * pitch + offset + lane;
    float sum = 0.0F;
    for (unsigned s = 0; s < steps; ++s)
      sum = __builtin_fmaf(query[s], key[s * kLanes], sum);
    for (unsigned shift = kLanes / 2; shift > 0; shift /= 2)
      sum += __shfl_xor(sum, shift);
    sum *= scale;
    if (lane == 0)
      scores[j] = sum;
    top = fmaxf(top, sum);
  }
  top = BlockReduce<Maximum>(top, shared);

  float mine[kMaxSteps] = {};
  float total = 0.0F;
  for (std::size_t j = wave; j < length; j += kWaves) {
    const float weight = expf(scores[j] - top);
    const float* value = values + j * pitch + offset + lane;
    total += weight;
    for (unsigned s = 0; s < steps; ++s)
      mine[s] = __builtin_fmaf(weight, value[s * kLanes], mine[s]);
  }
  // Every lane of a wave holds the same total: count one of them.
  total = BlockReduce<Sum>(lane == 0 ? total : 0.0F, shared);
  for (unsigned s = 0; s < steps; ++s)
    partial[wave * head_dim + s * kLanes + lane] = mine[s];
  __syncthreads();
  for (std::size_t d = threadIdx.x; d < head_dim; d += kThreads) {
    float sum = 0.0F;
    for (unsigned w = 0; w < kWaves; ++w)
      sum += partial[w * head_dim + d];
    y[head * head_dim + d] = sum / total;
  }
}

__global__ void RowScoresKernel(const float* q, const float* k, float* scores,
                                std::size_t kv_rows, std::size_t heads,
                                std::size_t kv_heads, std::size_t dim) {
  const std::size_t i = GlobalIndex();
  if (i >= heads * kv_rows)
    return;
  const std::size_t head = i / kv_rows;
  const float* query = q + head * dim;
  const float* key =
      k + (i % kv_rows * kv_heads + head / (heads / kv_heads)) * dim;
  float sum = 0.0F;
  for (std::size_t c = 0; c < dim; ++c)
    sum += query[c] * key[c];
  scores[i] = sum * rsqrtf(static_cast<float>(dim));
}

// One block per head, one thread per channel.
__global__ void RowValuesKernel(const float* scores, const float* v, float* y,
                                std::size_t kv_rows, std::size_t heads,
                                std::size_t kv_heads, std::size_t dim) {
  const std::size_t head = blockIdx.x;
  const std::size_t c = threadIdx.x;
  if (c >= dim)
    return;
  const float* weights = scores + head * kv_rows;
  const float* value = v + head / (heads / kv_heads) * dim + c;
  float sum = 0.0F;
  for (std::size_t p = 0; p < kv_rows; ++p)
    sum += weights[p] * value[p * kv_heads * dim];
  y[head * dim + c] = sum;
}

// One block per row.
__global__ void SoftmaxKernel(float* x, std::size_t rows, std::size_t cols,
                              std::size_t reach, std::size_t step) {
  __shared__ float scratch[kWaves];
  float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
  const std::size_t end = reach + step * (blockIdx.x % rows);
  float top = -INFINITY;
  for (std::size_t c = threadIdx.x; c < end; c += kThreads)
    top = fmaxf(top, row[c]);
  top = BlockReduce<Maximum>(top, scratch);
  float sum = 0.0F;
  for (std::size_t c = threadIdx.x; c < end; c += kThreads) {
    row[c] = expf(row[c] - top);
    sum += row[c];
  }
  const float scale = 1.0F / BlockReduce<Sum>(sum, scratch);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    row[c] = c < end ? row[c] * scale : 0.0F;
}

__global__ void SnakeKernel(float* x, const float* alpha,
                            const float* inverse_beta, std::size_t count,
                            std::size_t frequency, std::size_t channels,
                            bool per_channel) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t at =
      per_channel ? i % channels : i / channels % frequency;
  const float wave = sinf(alpha[at] * x[i]);
  x[i] += inverse_beta[at] * wave * wave;
}

/// The input position behind an output position and a tap along one axis, or
/// `size` when there is none.
__device__ __forceinline__ std::size_t Source(std::size_t output,
                                              std::size_t tap, std::size_t pad,
                                              std::size_t stride,
                                              std::size_t size,
                                              bool transposed) {
  if (!transposed)
    return output + tap < pad || output + tap - pad >= size
               ? size
               : output + tap - pad;
  if (output + pad < tap || (output + pad - tap) % stride != 0)
    return size;
  const std::size_t input = (output + pad - tap) / stride;
  return input < size ? input : size;
}

template<typename T>
__global__ void PatchesKernel(const float* x, T* y, PatchShape shape,
                              std::size_t first, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t channel = i % shape.channels;
  const std::size_t tap = i / shape.channels;
  const std::size_t tap_f = tap % shape.kernel.frequency;
  const std::size_t tap_t = tap / shape.kernel.frequency % shape.kernel.time;
  const std::size_t pixel =
      first + tap / (shape.kernel.frequency * shape.kernel.time);
  const std::size_t bins = shape.input.frequency * shape.stride.frequency;
  const std::size_t time =
      Source(pixel / bins, tap_t, shape.pad.time, shape.stride.time,
             shape.input.time, shape.transposed);
  const std::size_t bin =
      Source(pixel % bins, tap_f, shape.pad.frequency, shape.stride.frequency,
             shape.input.frequency, shape.transposed);
  Store(time == shape.input.time || bin == shape.input.frequency
            ? 0.0F
            : x[(time * shape.input.frequency + bin) * shape.channels +
                channel],
        y + i);
}

__global__ void AddUpsampledKernel(const float* x, float* y, std::size_t count,
                                   std::size_t frequency, std::size_t channels,
                                   std::size_t stride_t, std::size_t stride_f) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t pixel = i / channels;
  const std::size_t bins = frequency * stride_f;
  y[i] += x[(pixel / bins / stride_t * frequency + pixel % bins / stride_f) *
                channels +
            i % channels];
}

/// The decoder's final convolution: seven by seven over the whole image with
/// two outputs per pixel. Patches would carry 49 times more bytes than the
/// math needs at two outputs, so this reads the image directly. One thread
/// per output pixel; `x` and `w` are FP16, whose products are exact in FP32,
/// accumulated the way the planned gemm would, in a different order. `w` is
/// `[outputs][7][7][channels]` with channels a multiple of eight.
__global__ void OutputConvKernel(const std::uint16_t* x,
                                 const std::uint16_t* w, const float* bias,
                                 std::size_t time, std::size_t frequency,
                                 std::size_t channels, float* y) {
  const std::size_t pixel = GlobalIndex();
  if (pixel >= time * frequency)
    return;
  const std::size_t t = pixel / frequency;
  const std::size_t f = pixel % frequency;
  const std::size_t taps = 49 * channels;
  const std::uint16_t* const w1 = w + taps;
  float left = 0.0F;
  float right = 0.0F;
  for (std::size_t dt = 0; dt < 7; ++dt) {
    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(t) +
                               static_cast<std::ptrdiff_t>(dt) - 3;
    if (row < 0 || static_cast<std::size_t>(row) >= time)
      continue;
    for (std::size_t df = 0; df < 7; ++df) {
      const std::ptrdiff_t bin = static_cast<std::ptrdiff_t>(f) +
                                 static_cast<std::ptrdiff_t>(df) - 3;
      if (bin < 0 || static_cast<std::size_t>(bin) >= frequency)
        continue;
      const std::uint16_t* const from =
          x + (static_cast<std::size_t>(row) * frequency +
               static_cast<std::size_t>(bin)) *
                  channels;
      const std::uint16_t* const w0 = w + (dt * 7 + df) * channels;
      const std::uint16_t* const wo = w1 + (dt * 7 + df) * channels;
      std::size_t c = 0;
      for (; c + 8 <= channels; c += 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(from + c);
        const uint4 wv0 = *reinterpret_cast<const uint4*>(w0 + c);
        const uint4 wv1 = *reinterpret_cast<const uint4*>(wo + c);
        const std::uint16_t* const xs =
            reinterpret_cast<const std::uint16_t*>(&xv);
        const std::uint16_t* const ws0 =
            reinterpret_cast<const std::uint16_t*>(&wv0);
        const std::uint16_t* const ws1 =
            reinterpret_cast<const std::uint16_t*>(&wv1);
        for (unsigned k = 0; k < 8; ++k) {
          const float a = LoadF16(xs[k]);
          left += LoadF16(ws0[k]) * a;
          right += LoadF16(ws1[k]) * a;
        }
      }
      for (; c < channels; ++c) {
        const float a = LoadF16(from[c]);
        left += LoadF16(w0[c]) * a;
        right += LoadF16(wo[c]) * a;
      }
    }
  }
  float* const out = y + pixel * 2;
  out[0] = left + bias[0];
  out[1] = right + bias[1];
}

}  // namespace

void LaunchWiden(const std::uint16_t* x, float* y, std::size_t count,
                 hipStream_t stream) {
  WidenKernel<<<Blocks(count), kThreads, 0, stream>>>(x, y, count);
  RequireLaunch("widen");
}

void LaunchNarrowBf16(const float* x, std::uint16_t* y, std::size_t count,
                      hipStream_t stream) {
  NarrowKernel<ToBf16><<<Blocks(count), kThreads, 0, stream>>>(x, y, count);
  RequireLaunch("narrow to BF16");
}

void LaunchNarrowF16(const float* x, std::uint16_t* y, std::size_t count,
                     hipStream_t stream) {
  NarrowKernel<ToF16><<<Blocks(count), kThreads, 0, stream>>>(x, y, count);
  RequireLaunch("narrow to FP16");
}

void LaunchUnpack(const PackedMatrix& w, float* y, hipStream_t stream) {
  UnpackKernel<<<Blocks(w.outputs * w.inputs), kThreads, 0, stream>>>(w, y);
  RequireLaunch("unpack");
  UnpackEscapesKernel<<<Blocks(w.outputs), kThreads, 0, stream>>>(w, y);
  RequireLaunch("unpack escapes");
}

void LaunchGemvPacked(PackedGroup group, const float* x, bool accumulate,
                      hipStream_t stream) {
  std::size_t total = 0;
  for (std::size_t i = 0; i < kGemvGroup; ++i) {
    group.blocks[i] =
        static_cast<unsigned>((group.w[i].outputs + kWaves - 1) / kWaves);
    total += group.blocks[i];
  }
  GemvPackedKernel<<<Count(total), kThreads, 0, stream>>>(group, x, accumulate);
  RequireLaunch("packed row products");
}

void LaunchGemv(const Matrix& w, const float* x, float* y, bool accumulate,
                hipStream_t stream) {
  if (w.storage == Storage::kBf16)
    GemvKernel<<<Count(w.outputs), kThreads, 0, stream>>>(
        static_cast<const std::uint16_t*>(w.data), x, y, w.inputs, accumulate);
  else
    GemvKernel<<<Count(w.outputs), kThreads, 0, stream>>>(
        static_cast<const float*>(w.data), x, y, w.inputs, accumulate);
  RequireLaunch("row product");
}

void LaunchGemvGroup(const GemvGroup& group, const float* x,
                     std::size_t inputs, bool accumulate, hipStream_t stream) {
  std::size_t outputs = 0;
  for (const unsigned count : group.outputs)
    outputs += count;
  GemvGroupKernel<<<Count(outputs), kThreads, 0, stream>>>(group, x, inputs,
                                                           accumulate);
  RequireLaunch("row products");
}

void LaunchGather(const Matrix& table, const std::int32_t* ids,
                  std::size_t rows, float* y, hipStream_t stream) {
  const std::size_t count = rows * table.inputs;
  GatherKernel<<<Blocks(count), kThreads, 0, stream>>>(
      static_cast<const std::uint16_t*>(table.data), ids, y, count,
      table.inputs);
  RequireLaunch("gather");
}

void LaunchAddBias(float* y, std::size_t rows, std::size_t cols,
                   const float* bias, hipStream_t stream) {
  AddBiasKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      y, bias, rows * cols, cols);
  RequireLaunch("add bias");
}

void LaunchAdd(float* y, const float* x, float scale, std::size_t count,
               hipStream_t stream) {
  AddKernel<<<Blocks(count), kThreads, 0, stream>>>(y, x, scale, count);
  RequireLaunch("add");
}

void LaunchRmsNorm(const float* x, const float* gain, float* y,
                   std::size_t rows, std::size_t cols, float eps,
                   hipStream_t stream) {
  RmsNormKernel<<<Count(rows), kThreads, (kWaves + cols) * sizeof(float),
                  stream>>>(x, gain, y, cols, eps);
  RequireLaunch("norm");
}

void LaunchAddRmsNorm(float* x, const float* h, const float* gain, float* y,
                      std::size_t rows, std::size_t cols, float eps,
                      hipStream_t stream) {
  AddRmsNormKernel<<<Count(rows), kThreads, (kWaves + cols) * sizeof(float),
                     stream>>>(x, h, gain, y, cols, eps);
  RequireLaunch("add and norm");
}

void LaunchRmsNormSilu(float* y, const float* gain, const float* gate,
                       std::size_t rows, std::size_t cols, float eps,
                       hipStream_t stream) {
  RmsNormSiluKernel<<<Count(rows), kThreads, (kWaves + cols) * sizeof(float),
                      stream>>>(y, gain, gate, cols, eps);
  RequireLaunch("norm and gate");
}

void LaunchRmsNormRope(const float* x, std::size_t x_pitch, const float* gain,
                       float* y, const Ops::HeadShape& shape, float eps,
                       hipStream_t stream) {
  RmsNormRopeKernel<<<Count(shape.rows * shape.heads), kThreads,
                      (kWaves + shape.dim) * sizeof(float), stream>>>(
      x, x_pitch, gain, y, shape, eps);
  RequireLaunch("norm and rope");
}

void LaunchMulSilu(float* y, const float* gate, std::size_t count,
                   hipStream_t stream) {
  MulSiluKernel<<<Blocks(count), kThreads, 0, stream>>>(y, gate, count);
  RequireLaunch("silu gate");
}

void LaunchMulSigmoid(float* y, const float* gate, std::size_t gate_pitch,
                      std::size_t rows, std::size_t cols, hipStream_t stream) {
  MulSigmoidKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      y, gate, gate_pitch, rows * cols, cols);
  RequireLaunch("sigmoid gate");
}

void LaunchSilu(float* x, std::size_t count, hipStream_t stream) {
  SiluKernel<<<Blocks(count), kThreads, 0, stream>>>(x, count);
  RequireLaunch("silu");
}

void LaunchCopyColumns(const float* x, std::size_t x_pitch, float* y,
                       std::size_t y_pitch, std::size_t rows, std::size_t cols,
                       hipStream_t stream) {
  CopyColumnsKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      x, y, rows * cols, x_pitch, y_pitch, cols);
  RequireLaunch("copy columns");
}

void LaunchTranspose(const float* x, float* y, std::size_t count, std::size_t a,
                     std::size_t b, hipStream_t stream) {
  TransposeKernel<<<Blocks(count * a * b), kThreads, 0, stream>>>(
      x, y, count * a * b, a, b);
  RequireLaunch("transpose");
}

void LaunchReverseRows(const float* x, float* y, std::size_t rows,
                       std::size_t cols, hipStream_t stream) {
  ReverseRowsKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(x, y, rows,
                                                                  cols);
  RequireLaunch("reverse");
}

void LaunchInject(const float* state, const float* decay, const float* write,
                  float epsilon, float* h, std::size_t rows, std::size_t cols,
                  hipStream_t stream) {
  InjectKernel<<<Count(rows), kThreads, 0, stream>>>(state, decay, write, h,
                                                     cols, epsilon);
  RequireLaunch("loop boundary");
}

void LaunchScaleColumns(const float* x, const float* scale, float* y,
                        std::size_t rows, std::size_t cols,
                        hipStream_t stream) {
  ScaleColumnsKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      x, scale, y, rows * cols, cols);
  RequireLaunch("scale columns");
}

void LaunchCausalConvSilu(const float* x, const float* w, float* history,
                          float* y, std::size_t rows, std::size_t cols,
                          hipStream_t stream) {
  if (rows == 1) {
    CausalConvRowKernel<<<Blocks(cols), kThreads, 0, stream>>>(x, w, history, y,
                                                               cols);
    RequireLaunch("causal convolution");
    return;
  }
  CausalConvKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      x, w, history, y, rows * cols, cols);
  RequireLaunch("causal convolution");
  ShiftHistoryKernel<<<Blocks(cols), kThreads, 0, stream>>>(x, history, rows,
                                                            cols);
  RequireLaunch("convolution history");
}

void LaunchDeltaRule(const float* qkv, const float* beta, const float* decay,
                     const float* rate, const float* bias, float* state,
                     float* y, float* pre, const DeltaShape& shape,
                     hipStream_t stream) {
  if (shape.dim != kKeys)
    throw std::runtime_error("ACE Music delta rule: unsupported head size");
  if (shape.rows == 0)
    return;
  DeltaNormsKernel<<<Count(shape.rows * shape.heads), kKeys, 0, stream>>>(
      qkv, beta, decay, rate, bias, pre, shape.rows, shape.heads);
  RequireLaunch("delta rule norms");
  DeltaRuleKernel<<<Count(shape.heads * (kKeys / kValues)), kKeys, 0,
                    stream>>>(qkv, pre, state, y, shape.rows, shape.heads);
  RequireLaunch("delta rule");
}

bool LaunchRowAttention(const float* q, const float* k, const float* v,
                        float* y, const AttentionShape& shape,
                        std::size_t reach, hipStream_t stream) {
  const std::size_t shared =
      (kWaves + kWaves * shape.dim + reach) * sizeof(float);
  if (shape.dim % kLanes != 0 || shape.dim > 384 || shared > 65536)
    return false;
  RowAttentionKernel<<<Count(shape.heads), kThreads, shared, stream>>>(
      q, k, v, y, reach, shape.kv_heads, shape.heads / shape.kv_heads,
      shape.dim, 1.0F / std::sqrt(static_cast<float>(shape.dim)));
  RequireLaunch("row attention");
  return true;
}

void LaunchRowScores(const float* q, const float* k, float* scores,
                     const AttentionShape& shape, hipStream_t stream) {
  RowScoresKernel<<<Blocks(shape.heads * shape.kv_rows), kThreads, 0,
                    stream>>>(q, k, scores, shape.kv_rows, shape.heads,
                              shape.kv_heads, shape.dim);
  RequireLaunch("row scores");
}

void LaunchRowValues(const float* scores, const float* v, float* y,
                     const AttentionShape& shape, hipStream_t stream) {
  if (shape.dim > kThreads)
    throw std::runtime_error("ACE Music row values: unsupported head size");
  RowValuesKernel<<<Count(shape.heads), kThreads, 0, stream>>>(
      scores, v, y, shape.kv_rows, shape.heads, shape.kv_heads, shape.dim);
  RequireLaunch("row values");
}

void LaunchSoftmax(float* x, std::size_t heads, std::size_t rows,
                   std::size_t cols, std::size_t reach, std::size_t step,
                   hipStream_t stream) {
  SoftmaxKernel<<<Count(heads * rows), kThreads, 0, stream>>>(x, rows, cols,
                                                              reach, step);
  RequireLaunch("softmax");
}

void LaunchSnake(float* x, const float* alpha, const float* inverse_beta,
                 ImageShape shape, std::size_t channels, bool per_channel,
                 hipStream_t stream) {
  const std::size_t count = shape.time * shape.frequency * channels;
  SnakeKernel<<<Blocks(count), kThreads, 0, stream>>>(
      x, alpha, inverse_beta, count, shape.frequency, channels, per_channel);
  RequireLaunch("snake");
}

void LaunchPatches(const float* x, float* y, const PatchShape& shape,
                   std::size_t first, std::size_t pixels, hipStream_t stream) {
  const std::size_t count =
      pixels * shape.kernel.time * shape.kernel.frequency * shape.channels;
  PatchesKernel<<<Blocks(count), kThreads, 0, stream>>>(x, y, shape, first,
                                                        count);
  RequireLaunch("patches");
}

void LaunchPatchesF16(const float* x, std::uint16_t* y, const PatchShape& shape,
                      std::size_t first, std::size_t pixels,
                      hipStream_t stream) {
  const std::size_t count =
      pixels * shape.kernel.time * shape.kernel.frequency * shape.channels;
  PatchesKernel<<<Blocks(count), kThreads, 0, stream>>>(x, y, shape, first,
                                                        count);
  RequireLaunch("FP16 patches");
}

void LaunchOutputConvF16(const std::uint16_t* x, const std::uint16_t* w,
                         const float* bias, ImageShape shape,
                         std::size_t channels, float* y,
                         hipStream_t stream) {
  const std::size_t pixels = shape.time * shape.frequency;
  OutputConvKernel<<<Blocks(pixels), kThreads, 0, stream>>>(
      x, w, bias, shape.time, shape.frequency, channels, y);
  RequireLaunch("output convolution");
}

void LaunchAddUpsampled(const float* x, ImageShape shape, std::size_t channels,
                        ImageShape stride, float* y, hipStream_t stream) {
  const std::size_t count = shape.time * stride.time * shape.frequency *
                            stride.frequency * channels;
  AddUpsampledKernel<<<Blocks(count), kThreads, 0, stream>>>(
      x, y, count, shape.frequency, channels, stride.time, stride.frequency);
  RequireLaunch("upsample");
}

}  // namespace gufo::models::ace_music_flash::hip
