#include "tests/cpu_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#include "packed.hpp"

#if defined(ACE_MUSIC_FLASH_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

namespace gufo::models::ace_music_flash {
namespace {

template<typename Body>
void ParallelFor(std::size_t count, const Body& body) {
  const std::size_t threads = std::min<std::size_t>(
      count, std::max(1U, std::thread::hardware_concurrency()));
  if (threads < 2) {
    for (std::size_t i = 0; i < count; ++i)
      body(i);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t t = 0; t < threads; ++t)
    workers.emplace_back([&, t] {
      for (std::size_t i = count * t / threads; i < count * (t + 1) / threads;
           ++i)
        body(i);
    });
  for (std::thread& worker : workers)
    worker.join();
}

float Sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }
float SiluValue(float x) { return x * Sigmoid(x); }
float Softplus(float x) {
  return std::max(x, 0.0F) + std::log1p(std::exp(-std::fabs(x)));
}

float Dot(const float* a, const float* b, std::size_t count) {
  float sum = 0.0F;
  for (std::size_t i = 0; i < count; ++i)
    sum += a[i] * b[i];
  return sum;
}

/// `y = x w^T`, or added to `y`.
void Product(const float* x, std::size_t rows, std::size_t inputs,
             const float* w, std::size_t outputs, float* y, bool accumulate) {
#if defined(ACE_MUSIC_FLASH_ACCELERATE)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(rows),
              static_cast<int>(outputs), static_cast<int>(inputs), 1.0F, x,
              static_cast<int>(inputs), w, static_cast<int>(inputs),
              accumulate ? 1.0F : 0.0F, y, static_cast<int>(outputs));
#else
  ParallelFor(rows, [&](std::size_t r) {
    for (std::size_t o = 0; o < outputs; ++o)
      y[r * outputs + o] = Dot(x + r * inputs, w + o * inputs, inputs) +
                           (accumulate ? y[r * outputs + o] : 0.0F);
  });
#endif
}

class CpuOps final : public Ops {
public:
  void* Allocate(std::size_t bytes) override {
    void* data = std::calloc(std::max<std::size_t>(bytes, 1), 1);
    if (data == nullptr)
      throw std::bad_alloc();
    return data;
  }
  void Release(void* data) noexcept override { std::free(data); }
  void Upload(void* target, const void* source, std::size_t bytes) override {
    std::memcpy(target, source, bytes);
  }
  void Download(void* target, const void* source, std::size_t bytes) override {
    std::memcpy(target, source, bytes);
  }
  void Zero(float* x, std::size_t count) override {
    std::fill_n(x, count, 0.0F);
  }
  void Copy(float* y, const float* x, std::size_t count) override {
    std::copy_n(x, count, y);
  }

  void MatMul(const float* x, std::size_t rows, const Matrix& w, float* y,
              bool accumulate) override {
    if (w.storage == Storage::kPacked) {
      const PackedMatrix packed = PackedView(
          static_cast<const float*>(w.data), w.inputs, w.outputs);
      Product(x, rows, w.inputs, Unpack(packed).data(), w.outputs, y,
              accumulate);
      return;
    }
    if (w.storage == Storage::kF32) {
      Product(x, rows, w.inputs, static_cast<const float*>(w.data), w.outputs,
              y, accumulate);
      return;
    }
    wide_.resize(w.outputs * w.inputs);
    const auto* stored = static_cast<const std::uint16_t*>(w.data);
    ParallelFor(w.outputs, [&](std::size_t o) {
      for (std::size_t i = o * w.inputs; i < (o + 1) * w.inputs; ++i)
        wide_[i] = Widen(stored[i]);
    });
    Product(x, rows, w.inputs, wide_.data(), w.outputs, y, accumulate);
  }
  void Gather(const Matrix& table, std::span<const std::int32_t> ids,
              float* y) override {
    const auto* stored = static_cast<const std::uint16_t*>(table.data);
    for (std::size_t r = 0; r < ids.size(); ++r)
      for (std::size_t c = 0; c < table.inputs; ++c)
        y[r * table.inputs + c] =
            Widen(stored[static_cast<std::size_t>(ids[r]) * table.inputs + c]);
  }

  void AddBias(float* y, std::size_t rows, std::size_t cols,
               const float* bias) override {
    for (std::size_t i = 0; i < rows * cols; ++i)
      y[i] += bias[i % cols];
  }
  void Add(float* y, const float* x, float scale, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      y[i] += scale * x[i];
  }
  void RmsNorm(const float* x, const float* gain, float* y, std::size_t rows,
               std::size_t cols, float eps) override {
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = x + r * cols;
      const float scale =
          1.0F /
          std::sqrt(Dot(row, row, cols) / static_cast<float>(cols) + eps);
      for (std::size_t c = 0; c < cols; ++c)
        y[r * cols + c] = row[c] * scale * gain[c];
    }
  }
  void AddRmsNorm(float* x, const float* h, const float* gain, float* y,
                  std::size_t rows, std::size_t cols, float eps) override {
    Add(x, h, 1.0F, rows * cols);
    RmsNorm(x, gain, y, rows, cols, eps);
  }
  void RmsNormSilu(float* y, const float* gain, const float* gate,
                   std::size_t rows, std::size_t cols, float eps) override {
    RmsNorm(y, gain, y, rows, cols, eps);
    MulSilu(y, gate, rows * cols);
  }
  void MulSilu(float* y, const float* gate, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      y[i] *= SiluValue(gate[i]);
  }
  void MulSigmoid(float* y, const float* gate, std::size_t gate_pitch,
                  std::size_t rows, std::size_t cols) override {
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < cols; ++c)
        y[r * cols + c] *= Sigmoid(gate[r * gate_pitch + c]);
  }
  void Silu(float* x, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      x[i] = SiluValue(x[i]);
  }
  void CopyColumns(const float* x, std::size_t x_pitch, float* y,
                   std::size_t y_pitch, std::size_t rows,
                   std::size_t cols) override {
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(x + r * x_pitch, cols, y + r * y_pitch);
  }
  void Transpose(const float* x, float* y, std::size_t count, std::size_t a,
                 std::size_t b) override {
    for (std::size_t n = 0; n < count; ++n)
      for (std::size_t i = 0; i < a; ++i)
        for (std::size_t j = 0; j < b; ++j)
          y[(n * b + j) * a + i] = x[(n * a + i) * b + j];
  }
  void ReverseRows(const float* x, float* y, std::size_t rows,
                   std::size_t cols) override {
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(x + (rows - 1 - r) * cols, cols, y + r * cols);
  }

  void Inject(const float* state, const float* decay, const float* write,
              float epsilon, float* h, std::size_t rows,
              std::size_t cols) override {
    for (std::size_t r = 0; r < rows; ++r) {
      const float* s = state + r * cols;
      const float* w = write + r * cols;
      float along = 0.0F;
      if (epsilon > 0.0F) {
        for (std::size_t c = 0; c < cols; ++c)
          along += s[c] * decay[c] * w[c];
        along /= Dot(w, w, cols) + epsilon;
      }
      for (std::size_t c = 0; c < cols; ++c)
        h[r * cols + c] = s[c] * decay[c] - along * w[c] + w[c];
    }
  }
  void ScaleColumns(const float* x, const float* scale, float* y,
                    std::size_t rows, std::size_t cols) override {
    for (std::size_t i = 0; i < rows * cols; ++i)
      y[i] = x[i] * scale[i % cols];
  }

  void CausalConvSilu(const float* x, const float* w, float* history, float* y,
                      std::size_t rows, std::size_t cols) override {
    constexpr std::size_t kPast = 3;
    std::vector<float> all((rows + kPast) * cols);
    std::copy_n(history, kPast * cols, all.begin());
    std::copy_n(x, rows * cols,
                all.begin() + static_cast<std::ptrdiff_t>(kPast * cols));
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < cols; ++c) {
        float sum = 0.0F;
        for (std::size_t k = 0; k <= kPast; ++k)
          sum += w[c * (kPast + 1) + k] * all[(r + k) * cols + c];
        y[r * cols + c] = SiluValue(sum);
      }
    std::copy_n(all.begin() + static_cast<std::ptrdiff_t>(rows * cols),
                kPast * cols, history);
  }
  void DeltaRule(const float* qkv, const float* beta, const float* decay,
                 const float* rate, const float* bias, float* state, float* y,
                 const DeltaShape& shape) override {
    const std::size_t dim = shape.dim;
    const std::size_t width = shape.heads * dim;
    ParallelFor(shape.heads, [&](std::size_t h) {
      float* s = state + h * dim * dim;
      std::vector<float> delta(dim);
      for (std::size_t r = 0; r < shape.rows; ++r) {
        const float* q = qkv + r * 3 * width + h * dim;
        const float* k = q + width;
        const float* v = k + width;
        float* out = y + r * width + h * dim;
        const float q_scale = 1.0F / std::sqrt(Dot(q, q, dim) + 1e-6F) /
                              std::sqrt(static_cast<float>(dim));
        const float k_scale = 1.0F / std::sqrt(Dot(k, k, dim) + 1e-6F);
        const float keep = std::exp(
            -rate[h] * Softplus(decay[r * shape.heads + h] + bias[h]));
        const float write = Sigmoid(beta[r * shape.heads + h]);
        std::fill(delta.begin(), delta.end(), 0.0F);
        for (std::size_t i = 0; i < dim; ++i)
          for (std::size_t j = 0; j < dim; ++j) {
            s[i * dim + j] *= keep;
            delta[j] += k[i] * k_scale * s[i * dim + j];
          }
        for (std::size_t j = 0; j < dim; ++j)
          delta[j] = write * (v[j] - delta[j]);
        std::fill_n(out, dim, 0.0F);
        for (std::size_t i = 0; i < dim; ++i)
          for (std::size_t j = 0; j < dim; ++j) {
            s[i * dim + j] += k[i] * k_scale * delta[j];
            out[j] += q[i] * q_scale * s[i * dim + j];
          }
      }
    });
  }
  void RmsNormRope(const float* x, std::size_t x_pitch, const float* gain,
                   float* y, const HeadShape& shape, float eps) override {
    const std::size_t half = shape.rotary / 2;
    for (std::size_t n = 0; n < shape.rows * shape.heads; ++n) {
      float* head = y + n * shape.dim;
      RmsNorm(x + n * x_pitch, gain, head, 1, shape.dim, eps);
      for (std::size_t i = 0; i < half; ++i) {
        const float angle =
            static_cast<float>(shape.first + n / shape.heads) *
            (1.0F / std::pow(shape.base, static_cast<float>(i) /
                                             static_cast<float>(half)));
        const float cosine = std::cos(angle);
        const float sine = std::sin(angle);
        const float a = head[i];
        const float b = head[i + half];
        head[i] = a * cosine - b * sine;
        head[i + half] = b * cosine + a * sine;
      }
    }
  }
  void Attention(const float* q, const float* k, const float* v, float* y,
                 const AttentionShape& shape) override {
    const std::size_t group = shape.heads / shape.kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(shape.dim));
    ParallelFor(shape.rows, [&](std::size_t r) {
      const std::size_t reach =
          shape.causal ? shape.kv_rows - shape.rows + r + 1 : shape.kv_rows;
      std::vector<float> scores(reach);
      for (std::size_t h = 0; h < shape.heads; ++h) {
        const float* query = q + (r * shape.heads + h) * shape.dim;
        const std::size_t kv = h / group;
        float top = -INFINITY;
        for (std::size_t p = 0; p < reach; ++p) {
          scores[p] =
              scale *
              Dot(query, k + (p * shape.kv_heads + kv) * shape.dim, shape.dim);
          top = std::max(top, scores[p]);
        }
        float sum = 0.0F;
        for (float& score : scores)
          sum += score = std::exp(score - top);
        float* out = y + (r * shape.heads + h) * shape.dim;
        std::fill_n(out, shape.dim, 0.0F);
        for (std::size_t p = 0; p < reach; ++p) {
          const float* value = v + (p * shape.kv_heads + kv) * shape.dim;
          for (std::size_t c = 0; c < shape.dim; ++c)
            out[c] += scores[p] / sum * value[c];
        }
      }
    });
  }

  void Snake(float* x, const float* alpha, const float* inverse_beta,
             ImageShape shape, std::size_t channels,
             bool per_channel) override {
    ParallelFor(shape.time, [&](std::size_t t) {
      for (std::size_t f = 0; f < shape.frequency; ++f)
        for (std::size_t c = 0; c < channels; ++c) {
          float& value = x[(t * shape.frequency + f) * channels + c];
          const std::size_t i = per_channel ? c : f;
          const float wave = std::sin(alpha[i] * value);
          value += inverse_beta[i] * wave * wave;
        }
    });
  }
  void Conv2d(const float* x, ImageShape shape, std::size_t inputs,
              const float* w, const float* bias, std::size_t kernel,
              std::size_t outputs, float* y) override {
    const std::size_t area = kernel * kernel * inputs;
    const std::size_t pad = kernel / 2;
    std::vector<float> patches(shape.frequency * area);
    for (std::size_t t = 0; t < shape.time; ++t) {
      std::fill(patches.begin(), patches.end(), 0.0F);
      ParallelFor(shape.frequency, [&](std::size_t f) {
        for (std::size_t i = 0; i < kernel; ++i)
          for (std::size_t j = 0; j < kernel; ++j) {
            const std::size_t row = t + i - pad;
            const std::size_t bin = f + j - pad;
            if (row < shape.time && bin < shape.frequency)
              std::copy_n(x + (row * shape.frequency + bin) * inputs, inputs,
                          patches.data() + f * area +
                              (i * kernel + j) * inputs);
          }
      });
      float* out = y + t * shape.frequency * outputs;
      Product(patches.data(), shape.frequency, area, w, outputs, out, false);
      AddBias(out, shape.frequency, outputs, bias);
    }
  }
  void ConvTranspose2d(const float* x, ImageShape shape, std::size_t inputs,
                       const float* w, const float* bias, ImageShape stride,
                       std::size_t outputs, float* y) override {
    const std::size_t kernel_t = TransposedKernel(stride.time);
    const std::size_t kernel_f = TransposedKernel(stride.frequency);
    const std::size_t pad_t = (kernel_t - stride.time) / 2;
    const std::size_t pad_f = (kernel_f - stride.frequency) / 2;
    const std::size_t times = shape.time * stride.time;
    const std::size_t bins = shape.frequency * stride.frequency;
    const std::size_t area = kernel_t * kernel_f * inputs;
    // Output o reads input i through kernel tap o + pad - stride * i.
    std::vector<float> patches(bins * area);
    for (std::size_t t = 0; t < times; ++t) {
      std::fill(patches.begin(), patches.end(), 0.0F);
      ParallelFor(bins, [&](std::size_t f) {
        for (std::size_t i = (t + pad_t) % stride.time; i < kernel_t;
             i += stride.time)
          for (std::size_t j = (f + pad_f) % stride.frequency; j < kernel_f;
               j += stride.frequency) {
            if (t + pad_t < i || f + pad_f < j)
              continue;
            const std::size_t row = (t + pad_t - i) / stride.time;
            const std::size_t bin = (f + pad_f - j) / stride.frequency;
            if (row < shape.time && bin < shape.frequency)
              std::copy_n(x + (row * shape.frequency + bin) * inputs, inputs,
                          patches.data() + f * area +
                              (i * kernel_f + j) * inputs);
          }
      });
      float* out = y + t * bins * outputs;
      Product(patches.data(), bins, area, w, outputs, out, false);
      AddBias(out, bins, outputs, bias);
    }
  }
  void AddUpsampled(const float* x, ImageShape shape, std::size_t channels,
                    ImageShape stride, float* y) override {
    const std::size_t bins = shape.frequency * stride.frequency;
    ParallelFor(shape.time * stride.time, [&](std::size_t t) {
      for (std::size_t f = 0; f < bins; ++f)
        for (std::size_t c = 0; c < channels; ++c)
          y[(t * bins + f) * channels + c] +=
              x[(t / stride.time * shape.frequency + f / stride.frequency) *
                    channels +
                c];
    });
  }

private:
  static float Widen(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
  }
  std::vector<float> wide_;
};

}  // namespace

std::unique_ptr<Ops> MakeCpuOps() { return std::make_unique<CpuOps>(); }

}  // namespace gufo::models::ace_music_flash
