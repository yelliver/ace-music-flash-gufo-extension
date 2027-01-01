#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_OPS_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_OPS_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

namespace gufo::models::ace_music_flash {

/// How a matrix is stored: FP32 (the decoder), BF16 (the released towers), or
/// BF16 packed to 12 bits without loss (packed.hpp; the language model).
enum class Storage { kF32, kBf16, kPacked };

/// A weight matrix in device memory, `[outputs][inputs]`, row-major.
struct Matrix {
  const void* data{nullptr};
  std::size_t outputs{0};
  std::size_t inputs{0};
  Storage storage{Storage::kF32};
};

/// One of several products of the same input.
struct Product {
  Matrix w;
  float* y;
};

/// The gated delta rule of one Qwen3.5 linear-attention layer: `heads` heads
/// with `dim` key and `dim` value channels.
struct DeltaShape {
  std::size_t rows;
  std::size_t heads;
  std::size_t dim;
};

/// Attention of `rows` queries over `kv_rows` keys and values.
struct AttentionShape {
  std::size_t rows;
  std::size_t kv_rows;
  std::size_t heads;
  std::size_t kv_heads;
  std::size_t dim;
  /// Query r reads only the keys up to `kv_rows - rows + r`.
  bool causal;
};

/// Images are `[time][frequency][channels]`, row-major.
struct ImageShape {
  std::size_t time;
  std::size_t frequency;
};

/// The operators the model graphs are written in, with FP32 activations. The
/// product runs hip/hip_ops.cpp; the tests also run a CPU implementation, so
/// the graphs are checked against the official code without a GPU and each GPU
/// operator against its CPU twin without the model.
///
/// Matrices are row-major with contiguous rows. Pointers other than host spans
/// are device memory from `Allocate` and may point inside a buffer. Calls run
/// in order and may return before the work is done; `Download` waits. Every
/// call throws std::runtime_error on failure.
class Ops {
public:
  virtual ~Ops() = default;

  /// Zero-filled memory for `bytes` bytes.
  [[nodiscard]] virtual void* Allocate(std::size_t bytes) = 0;
  virtual void Release(void* data) noexcept = 0;
  virtual void Upload(void* target, const void* source, std::size_t bytes) = 0;
  virtual void Download(void* target, const void* source,
                        std::size_t bytes) = 0;
  virtual void Zero(float* x, std::size_t count) = 0;
  virtual void Copy(float* y, const float* x, std::size_t count) = 0;

  /// `y[r][o] = sum_i w[o][i] x[r][i]`, added to `y` when `accumulate`.
  virtual void MatMul(const float* x, std::size_t rows, const Matrix& w,
                      float* y, bool accumulate) = 0;
  /// `MatMul(x, rows, w, y, false)` for each of `products`, whose matrices
  /// have the same number of inputs.
  virtual void MatMulEach(const float* x, std::size_t rows,
                          std::span<const Product> products) {
    for (const Product& product : products)
      MatMul(x, rows, product.w, product.y, false);
  }
  /// `y[r] = table[ids[r]]`; `table` is BF16, `[outputs = rows][inputs =
  /// width]`.
  virtual void Gather(const Matrix& table, std::span<const std::int32_t> ids,
                      float* y) = 0;

  /// `y[r][c] += bias[c]`.
  virtual void AddBias(float* y, std::size_t rows, std::size_t cols,
                       const float* bias) = 0;
  /// `y[i] += scale x[i]`.
  virtual void Add(float* y, const float* x, float scale,
                   std::size_t count) = 0;
  /// `y[r][c] = x[r][c] / sqrt(mean_c(x[r]^2) + eps) * gain[c]`; `y` may be
  /// `x`.
  virtual void RmsNorm(const float* x, const float* gain, float* y,
                       std::size_t rows, std::size_t cols, float eps) = 0;
  /// `x += h`, then RmsNorm of `x` into `y`.
  virtual void AddRmsNorm(float* x, const float* h, const float* gain, float* y,
                          std::size_t rows, std::size_t cols, float eps) = 0;
  /// RmsNorm of `y` in place, then `y[i] *= silu(gate[i])`.
  virtual void RmsNormSilu(float* y, const float* gain, const float* gate,
                           std::size_t rows, std::size_t cols, float eps) = 0;
  /// `y[i] *= silu(gate[i])`.
  virtual void MulSilu(float* y, const float* gate, std::size_t count) = 0;
  /// `y[r][c] *= sigmoid(gate[r * gate_pitch + c])`.
  virtual void MulSigmoid(float* y, const float* gate, std::size_t gate_pitch,
                          std::size_t rows, std::size_t cols) = 0;
  /// `x[i] = silu(x[i])`.
  virtual void Silu(float* x, std::size_t count) = 0;
  /// Copies `cols` columns of `rows` rows between row pitches (in floats).
  virtual void CopyColumns(const float* x, std::size_t x_pitch, float* y,
                           std::size_t y_pitch, std::size_t rows,
                           std::size_t cols) = 0;
  /// `y[n][b][a] = x[n][a][b]`; `y` must not overlap `x`.
  virtual void Transpose(const float* x, float* y, std::size_t count,
                         std::size_t a, std::size_t b) = 0;
  /// `y[r] = x[rows - 1 - r]`; `y` must not overlap `x`.
  virtual void ReverseRows(const float* x, float* y, std::size_t rows,
                           std::size_t cols) = 0;

  /// The loop boundary: `h[r][c] = state[r][c] decay[c] + write[r][c]`. With
  /// `epsilon > 0` the decayed state first loses its component along
  /// `write[r]`: `s - (s . w) / (w . w + epsilon) w`. `h` may be `state`.
  virtual void Inject(const float* state, const float* decay,
                      const float* write, float epsilon, float* h,
                      std::size_t rows, std::size_t cols) = 0;
  /// `y[r][c] = x[r][c] scale[c]`; `y` may be `x`.
  virtual void ScaleColumns(const float* x, const float* scale, float* y,
                            std::size_t rows, std::size_t cols) = 0;

  /// A causal depthwise convolution of kernel 4 with SiLU:
  /// `y[r][c] = silu(sum_k w[c][k] x[r - 3 + k][c])`, where rows -3..-1 are
  /// `history` (`[3][cols]`), which then becomes the last three input rows.
  virtual void CausalConvSilu(const float* x, const float* w, float* history,
                              float* y, std::size_t rows,
                              std::size_t cols) = 0;
  /// The gated delta rule. `qkv` holds q, k and v side by side, `[rows][3 *
  /// heads * dim]`, not yet normalized; `beta` and `decay` are
  /// `[rows][heads]`, `rate` and `bias` `[heads]`; `state` is
  /// `[heads][dim][dim]` (key, value) and is updated; `y` is `[rows][heads *
  /// dim]`. Per row and head, with q and k scaled by 1 / sqrt(sum of squares +
  /// 1e-6) and q also by 1 / sqrt(dim):
  ///   S *= exp(-rate softplus(decay + bias))
  ///   S += k (sigmoid(beta) (v - k^T S))
  ///   y = q^T S
  virtual void DeltaRule(const float* qkv, const float* beta,
                         const float* decay, const float* rate,
                         const float* bias, float* state, float* y,
                         const DeltaShape& shape) = 0;

  /// RmsNorm of every head `x[r * heads + h]`, `x_pitch` apart, into `y`,
  /// `[rows][heads * dim]`, which may be `x` with equal pitches. Then the
  /// first `rotary` channels turn by position `first + r`: channel i pairs
  /// with `i + rotary / 2`, at the angle `position * base^(-2 i / rotary)`.
  struct HeadShape {
    std::size_t rows;
    std::size_t heads;
    std::size_t dim;
    std::size_t rotary;
    std::size_t first;
    float base;
  };
  virtual void RmsNormRope(const float* x, std::size_t x_pitch,
                           const float* gain, float* y, const HeadShape& shape,
                           float eps) = 0;
  /// Scaled dot-product attention. `q` is `[rows][heads * dim]`, `k` and `v`
  /// are `[kv_rows][kv_heads * dim]`; head h reads kv head
  /// `h / (heads / kv_heads)`.
  virtual void Attention(const float* q, const float* k, const float* v,
                         float* y, const AttentionShape& shape) = 0;

  /// `x[t][f][c] += inverse_beta[i] sin(alpha[i] x)^2` in place, where i is f,
  /// or c when `per_channel`.
  virtual void Snake(float* x, const float* alpha, const float* inverse_beta,
                     ImageShape shape, std::size_t channels,
                     bool per_channel) = 0;
  /// A convolution of odd square kernel `kernel` with stride 1 and zero
  /// padding `kernel / 2`. `w` is `[out][kernel][kernel][in]`, FP32.
  virtual void Conv2d(const float* x, ImageShape shape, std::size_t inputs,
                      const float* w, const float* bias, std::size_t kernel,
                      std::size_t outputs, float* y) = 0;
  /// A transposed convolution. `w` is `[out][kernel_t][kernel_f][in]`, FP32,
  /// with kernel `max(3, 2 stride)` and padding `(kernel - stride) / 2` per
  /// axis, so the output is `stride` times the input.
  virtual void ConvTranspose2d(const float* x, ImageShape shape,
                               std::size_t inputs, const float* w,
                               const float* bias, ImageShape stride,
                               std::size_t outputs, float* y) = 0;
  /// Repeats every pixel `stride` times per axis and adds it to `y`.
  virtual void AddUpsampled(const float* x, ImageShape shape,
                            std::size_t channels, ImageShape stride,
                            float* y) = 0;

  /// JSON with the calls and milliseconds of every operator since the last
  /// call, or empty when this is not being measured.
  [[nodiscard]] virtual std::string TakeProfile() { return {}; }
};

constexpr std::size_t TransposedKernel(std::size_t stride) {
  return stride * 2 > 3 ? stride * 2 : 3;
}

/// Device memory owned by an `Ops`, which must outlive it.
template<typename T>
class DeviceArray {
public:
  DeviceArray() = default;
  DeviceArray(Ops& ops, std::size_t count)
      : ops_(&ops),
        data_(static_cast<T*>(ops.Allocate(count * sizeof(T)))),
        count_(count) {}
  DeviceArray(Ops& ops, std::span<const T> values)
      : DeviceArray(ops, values.size()) {
    ops.Upload(data_, values.data(), values.size_bytes());
  }
  ~DeviceArray() {
    if (data_ != nullptr)
      ops_->Release(data_);
  }
  DeviceArray(DeviceArray&& other) noexcept
      : ops_(other.ops_),
        data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}
  DeviceArray& operator=(DeviceArray&& other) noexcept {
    std::swap(ops_, other.ops_);
    std::swap(data_, other.data_);
    std::swap(count_, other.count_);
    return *this;
  }

  /// Grows to at least `count` elements; the contents are lost when it does.
  void Reserve(Ops& ops, std::size_t count) {
    if (count_ < count) {
      *this = DeviceArray();
      *this = DeviceArray(ops, count);
    }
  }

  [[nodiscard]] T* get() const { return data_; }
  [[nodiscard]] std::size_t size() const { return count_; }

private:
  Ops* ops_{nullptr};
  T* data_{nullptr};
  std::size_t count_{0};
};

using Buffer = DeviceArray<float>;

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_OPS_HPP_
