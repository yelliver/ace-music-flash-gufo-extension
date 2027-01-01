#include "hip/hip_ops.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "hip/kernels.hpp"
#include "hip/planned_gemm.hpp"

namespace gufo::models::ace_music_flash::hip {
namespace {

/// Query rows per attention pass; bounds the score matrix of a long song.
constexpr std::size_t kQueryRows = 1024;
/// Floats of convolution patches per pass.
constexpr std::size_t kPatchFloats = std::size_t{1} << 25U;

void Require(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error("ACE Music " + std::string(operation) + ": " +
                             hipGetErrorString(status));
}

void RequireBlas(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("ACE Music " + std::string(operation) +
                             ": hipBLAS status " +
                             std::to_string(static_cast<int>(status)));
}

int Int(std::size_t value) { return static_cast<int>(value); }

/// Fewer rows than this take the FP32 path: gufo's plan ranks start here.
constexpr std::size_t kPlannedRows = 64;

class HipOps final : public Ops {
public:
  explicit HipOps(Numerics numerics) : numerics_(numerics) {
    try {
      Require(hipStreamCreate(&stream_), "hipStreamCreate");
      RequireBlas(hipblasCreate(&blas_), "hipblasCreate");
      RequireBlas(hipblasSetStream(blas_, stream_), "hipblasSetStream");
      planned_ = std::make_unique<PlannedGemm>();
    } catch (...) {
      Destroy();
      throw;
    }
  }
  ~HipOps() override {
    // These release through this object, so they go before the stream.
    wide_ = Buffer();
    scores_ = Buffer();
    patches_ = Buffer();
    delta_pre_ = Buffer();
    narrow_ = DeviceArray<std::uint16_t>();
    taps_ = DeviceArray<std::uint16_t>();
    rows_ = DeviceArray<std::int32_t>();
    Destroy();
  }
  HipOps(const HipOps&) = delete;
  HipOps& operator=(const HipOps&) = delete;

  void* Allocate(std::size_t bytes) override {
    void* data = nullptr;
    bytes = std::max<std::size_t>(bytes, 1);
    Require(hipMalloc(&data, bytes), "hipMalloc");
    if (const hipError_t status = hipMemset(data, 0, bytes);
        status != hipSuccess) {
      (void)hipFree(data);
      Require(status, "hipMemset");
    }
    return data;
  }
  void Release(void* data) noexcept override {
    (void)hipStreamSynchronize(stream_);
    (void)hipFree(data);
  }
  // Host copies do not run in the stream, so earlier work must finish first.
  void Upload(void* target, const void* source, std::size_t bytes) override {
    Synchronize();
    Require(hipMemcpy(target, source, bytes, hipMemcpyHostToDevice), "upload");
  }
  void Download(void* target, const void* source, std::size_t bytes) override {
    Synchronize();
    Require(hipMemcpy(target, source, bytes, hipMemcpyDeviceToHost),
            "download");
  }
  void Zero(float* x, std::size_t count) override {
    const Measure measure(*this, "Zero");
    Require(hipMemsetAsync(x, 0, count * sizeof(float), stream_), "zero");
  }
  void Copy(float* y, const float* x, std::size_t count) override {
    const Measure measure(*this, "Copy");
    Require(hipMemcpyAsync(y, x, count * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "copy");
  }

  void MatMul(const float* x, std::size_t rows, const Matrix& w, float* y,
              bool accumulate) override {
    const Measure measure(*this, "MatMul");
    const Product product{w, y};
    Products(x, rows, {&product, 1}, accumulate);
  }
  void MatMulEach(const float* x, std::size_t rows,
                  std::span<const Product> products) override {
    const Measure measure(*this, "MatMulEach");
    Products(x, rows, products, false);
  }
  void Gather(const Matrix& table, std::span<const std::int32_t> ids,
              float* y) override {
    const Measure measure(*this, "Gather");
    for (const std::int32_t id : ids)
      if (id < 0 || static_cast<std::size_t>(id) >= table.outputs)
        throw std::runtime_error("ACE Music gather: a row is out of range");
    rows_.Reserve(*this, ids.size());
    Upload(rows_.get(), ids.data(), ids.size_bytes());
    LaunchGather(table, rows_.get(), ids.size(), y, stream_);
  }

  void AddBias(float* y, std::size_t rows, std::size_t cols,
               const float* bias) override {
    const Measure measure(*this, "AddBias");
    LaunchAddBias(y, rows, cols, bias, stream_);
  }
  void Add(float* y, const float* x, float scale, std::size_t count) override {
    const Measure measure(*this, "Add");
    LaunchAdd(y, x, scale, count, stream_);
  }
  void RmsNorm(const float* x, const float* gain, float* y, std::size_t rows,
               std::size_t cols, float eps) override {
    const Measure measure(*this, "RmsNorm");
    LaunchRmsNorm(x, gain, y, rows, cols, eps, stream_);
  }
  void AddRmsNorm(float* x, const float* h, const float* gain, float* y,
                  std::size_t rows, std::size_t cols, float eps) override {
    const Measure measure(*this, "AddRmsNorm");
    LaunchAddRmsNorm(x, h, gain, y, rows, cols, eps, stream_);
  }
  void RmsNormSilu(float* y, const float* gain, const float* gate,
                   std::size_t rows, std::size_t cols, float eps) override {
    const Measure measure(*this, "RmsNormSilu");
    LaunchRmsNormSilu(y, gain, gate, rows, cols, eps, stream_);
  }
  void MulSilu(float* y, const float* gate, std::size_t count) override {
    const Measure measure(*this, "MulSilu");
    LaunchMulSilu(y, gate, count, stream_);
  }
  void MulSigmoid(float* y, const float* gate, std::size_t gate_pitch,
                  std::size_t rows, std::size_t cols) override {
    const Measure measure(*this, "MulSigmoid");
    LaunchMulSigmoid(y, gate, gate_pitch, rows, cols, stream_);
  }
  void Silu(float* x, std::size_t count) override {
    const Measure measure(*this, "Silu");
    LaunchSilu(x, count, stream_);
  }
  void CopyColumns(const float* x, std::size_t x_pitch, float* y,
                   std::size_t y_pitch, std::size_t rows,
                   std::size_t cols) override {
    const Measure measure(*this, "CopyColumns");
    LaunchCopyColumns(x, x_pitch, y, y_pitch, rows, cols, stream_);
  }
  void Transpose(const float* x, float* y, std::size_t count, std::size_t a,
                 std::size_t b) override {
    const Measure measure(*this, "Transpose");
    LaunchTranspose(x, y, count, a, b, stream_);
  }
  void ReverseRows(const float* x, float* y, std::size_t rows,
                   std::size_t cols) override {
    const Measure measure(*this, "ReverseRows");
    LaunchReverseRows(x, y, rows, cols, stream_);
  }
  void Inject(const float* state, const float* decay, const float* write,
              float epsilon, float* h, std::size_t rows,
              std::size_t cols) override {
    const Measure measure(*this, "Inject");
    LaunchInject(state, decay, write, epsilon, h, rows, cols, stream_);
  }
  void ScaleColumns(const float* x, const float* scale, float* y,
                    std::size_t rows, std::size_t cols) override {
    const Measure measure(*this, "ScaleColumns");
    LaunchScaleColumns(x, scale, y, rows, cols, stream_);
  }

  void CausalConvSilu(const float* x, const float* w, float* history, float* y,
                      std::size_t rows, std::size_t cols) override {
    const Measure measure(*this, "CausalConvSilu");
    LaunchCausalConvSilu(x, w, history, y, rows, cols, stream_);
  }
  void DeltaRule(const float* qkv, const float* beta, const float* decay,
                 const float* rate, const float* bias, float* state, float* y,
                 const DeltaShape& shape) override {
    const Measure measure(*this, "DeltaRule");
    delta_pre_.Reserve(*this, shape.rows * shape.heads * 4);
    LaunchDeltaRule(qkv, beta, decay, rate, bias, state, y, delta_pre_.get(),
                    shape, stream_);
  }
  void RmsNormRope(const float* x, std::size_t x_pitch, const float* gain,
                   float* y, const HeadShape& shape, float eps) override {
    const Measure measure(*this, "RmsNormRope");
    LaunchRmsNormRope(x, x_pitch, gain, y, shape, eps, stream_);
  }

  void Attention(const float* q, const float* k, const float* v, float* y,
                 const AttentionShape& shape) override {
    const Measure measure(*this, "Attention");
    const std::size_t width = shape.heads * shape.dim;
    // The same vector result as in MatMul, for one key as for one query.
    if (shape.rows == 1 || shape.kv_rows == 1) {
      for (std::size_t row = 0; row < shape.rows; ++row) {
        AttentionShape one = shape;
        one.rows = 1;
        const std::size_t reach = shape.causal
                                      ? shape.kv_rows - shape.rows + row + 1
                                      : shape.kv_rows;
        if (LaunchRowAttention(q + row * width, k, v, y + row * width, one,
                               reach, stream_))
          continue;
        scores_.Reserve(*this, shape.heads * shape.kv_rows);
        LaunchRowScores(q + row * width, k, scores_.get(), one, stream_);
        LaunchSoftmax(scores_.get(), shape.heads, 1, shape.kv_rows, reach, 0,
                      stream_);
        LaunchRowValues(scores_.get(), v, y + row * width, one, stream_);
      }
      return;
    }
    for (std::size_t first = 0; first < shape.rows;) {
      // No pass may be left with a single row.
      std::size_t rows = std::min(kQueryRows, shape.rows - first);
      if (shape.rows - first - rows == 1)
        --rows;
      AttendRows(q + first * width, k, v, y + first * width, rows,
                 shape.causal ? shape.kv_rows - shape.rows + first + 1
                              : shape.kv_rows,
                 shape);
      first += rows;
    }
  }

  void Snake(float* x, const float* alpha, const float* inverse_beta,
             ImageShape shape, std::size_t channels,
             bool per_channel) override {
    const Measure measure(*this, "Snake");
    LaunchSnake(x, alpha, inverse_beta, shape, channels, per_channel, stream_);
  }
  void Conv2d(const float* x, ImageShape shape, std::size_t inputs,
              const float* w, const float* bias, std::size_t kernel,
              std::size_t outputs, float* y) override {
    const Measure measure(*this, "Conv2d");
    // The decoder's final convolution: at two outputs the patches would
    // carry 49 times more bytes than the math needs, so it reads the image
    // directly, rounding the inputs to FP16 like the planned gemm does.
    if (numerics_ == Numerics::kOfficial && kernel == 7 && outputs == 2 &&
        inputs % 8 == 0) {
      const std::size_t pixels = shape.time * shape.frequency;
      narrow_.Reserve(*this, pixels * inputs);
      LaunchNarrowF16(x, narrow_.get(), pixels * inputs, stream_);
      taps_.Reserve(*this, outputs * 49 * inputs);
      LaunchNarrowF16(w, taps_.get(), outputs * 49 * inputs, stream_);
      LaunchOutputConvF16(narrow_.get(), taps_.get(), bias, shape, inputs, y,
                          stream_);
      return;
    }
    Convolve(x,
             {.input = shape,
              .stride = {1, 1},
              .kernel = {kernel, kernel},
              .pad = {kernel / 2, kernel / 2},
              .channels = inputs,
              .transposed = false},
             w, bias, outputs, y);
  }
  void ConvTranspose2d(const float* x, ImageShape shape, std::size_t inputs,
                       const float* w, const float* bias, ImageShape stride,
                       std::size_t outputs, float* y) override {
    const Measure measure(*this, "ConvTranspose2d");
    const ImageShape kernel{TransposedKernel(stride.time),
                            TransposedKernel(stride.frequency)};
    if (stride.time == 1 && stride.frequency > 1) {
      ConvolvePhases(x, shape, inputs, w, bias, stride.frequency, outputs, y);
      return;
    }
    Convolve(x,
             {.input = shape,
              .stride = stride,
              .kernel = kernel,
              .pad = {(kernel.time - stride.time) / 2,
                      (kernel.frequency - stride.frequency) / 2},
              .channels = inputs,
              .transposed = true},
             w, bias, outputs, y);
  }
  void AddUpsampled(const float* x, ImageShape shape, std::size_t channels,
                    ImageShape stride, float* y) override {
    const Measure measure(*this, "AddUpsampled");
    LaunchAddUpsampled(x, shape, channels, stride, y, stream_);
  }

  std::string TakeProfile() override {
    if (!profiling_)
      return {};
    std::string text = "{";
    for (const auto& [name, cost] : profile_) {
      char item[128];
      std::snprintf(item, sizeof(item), "%s\"%s\":{\"calls\":%zu,\"ms\":%.1f}",
                    text.size() > 1 ? "," : "", name.c_str(), cost.calls,
                    cost.ms);
      text += item;
    }
    profile_.clear();
    return text + "}";
  }

private:
  struct Cost {
    std::size_t calls{0};
    double ms{0.0};
  };
  /// Adds the time of the outermost operator to the profile. Waiting for
  /// each one slows the run, so the shares matter, not the sum.
  class Measure {
  public:
    Measure(HipOps& ops, const char* name) : ops_(ops), name_(name) {
      if (ops_.profiling_ && ops_.depth_++ == 0)
        start_ = std::chrono::steady_clock::now();
    }
    ~Measure() {
      if (!ops_.profiling_ || --ops_.depth_ != 0)
        return;
      (void)hipStreamSynchronize(ops_.stream_);
      Cost& cost = ops_.profile_[name_];
      ++cost.calls;
      cost.ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start_)
                     .count();
    }
    Measure(const Measure&) = delete;
    Measure& operator=(const Measure&) = delete;

  private:
    HipOps& ops_;
    const char* name_;
    std::chrono::steady_clock::time_point start_;
  };

  void Synchronize() { Require(hipStreamSynchronize(stream_), "stream"); }
  void Destroy() noexcept {
    planned_.reset();
    if (blas_ != nullptr)
      (void)hipblasDestroy(blas_);
    if (stream_ != nullptr)
      (void)hipStreamDestroy(stream_);
    blas_ = nullptr;
    stream_ = nullptr;
  }

  /// The products of `x` with every weight, `[rows][inputs]` each.
  void Products(const float* x, std::size_t rows,
                std::span<const Product> products, bool accumulate) {
    if (rows == 1) {
      RowProducts(x, products, accumulate);
      return;
    }
    bool narrowed = false;
    for (const auto& [w, y] : products) {
      const std::size_t count = w.outputs * w.inputs;
      if (w.storage == Storage::kBf16 && Plans(GemmType::kBf16, w.outputs, rows,
                                               w.inputs, w.outputs)) {
        if (!narrowed) {
          narrow_.Reserve(*this, rows * w.inputs);
          LaunchNarrowBf16(x, narrow_.get(), rows * w.inputs, stream_);
          narrowed = true;
        }
        planned_->Run(Shape(GemmType::kBf16, w.outputs, rows, w.inputs,
                            w.outputs),
                      w.data, narrow_.get(), accumulate ? 1.0F : 0.0F, y,
                      stream_);
        continue;
      }
      const float* weights = static_cast<const float*>(w.data);
      if (w.storage != Storage::kF32) {
        wide_.Reserve(*this, count);
        if (w.storage == Storage::kBf16)
          LaunchWiden(static_cast<const std::uint16_t*>(w.data), wide_.get(),
                      count, stream_);
        else
          LaunchUnpack(PackedView(weights, w.inputs, w.outputs), wide_.get(),
                       stream_);
        weights = wide_.get();
      }
      Multiply(x, rows, w.inputs, weights, w.outputs, y, w.outputs, accumulate);
    }
  }

  /// The same for one row, which is how the language model decodes. Reading
  /// the weights and the launches themselves are what costs there, so
  /// products share a launch. rocBLAS has no loadable FP32 kernel for a
  /// vector result on gfx1151 anyway.
  void RowProducts(const float* x, std::span<const Product> products,
                   bool accumulate) {
    const auto all = [&](Storage storage) {
      return !products.empty() && products.size() <= kGemvGroup &&
             std::ranges::all_of(products, [&](const Product& product) {
               return product.w.storage == storage &&
                      product.w.inputs % 8 == 0 &&
                      product.w.inputs == products.front().w.inputs;
             });
    };
    if (all(Storage::kPacked)) {
      PackedGroup group{};
      for (std::size_t i = 0; i < products.size(); ++i) {
        const Matrix& w = products[i].w;
        group.w[i] = PackedView(static_cast<const float*>(w.data), w.inputs,
                                w.outputs);
        group.y[i] = products[i].y;
      }
      LaunchGemvPacked(group, x, accumulate, stream_);
      return;
    }
    if (all(Storage::kBf16)) {
      GemvGroup group{};
      for (std::size_t i = 0; i < products.size(); ++i) {
        group.w[i] = static_cast<const std::uint16_t*>(products[i].w.data);
        group.y[i] = products[i].y;
        group.outputs[i] = static_cast<unsigned>(products[i].w.outputs);
      }
      LaunchGemvGroup(group, x, products.front().w.inputs, accumulate, stream_);
      return;
    }
    for (const Product& product : products) {
      if (product.w.storage == Storage::kPacked)
        RowProducts(x, {&product, 1}, accumulate);
      else
        LaunchGemv(product.w, x, product.y, accumulate, stream_);
    }
  }

  static PlannedGemm::Shape Shape(GemmType type, std::size_t outputs,
                                  std::size_t rows, std::size_t inputs,
                                  std::size_t pitch) {
    return {type, Int(outputs), Int(rows), Int(inputs), Int(pitch)};
  }
  /// Whether a product runs in `type` under the official numerics.
  bool Plans(GemmType type, std::size_t outputs, std::size_t rows,
             std::size_t inputs, std::size_t pitch) {
    return numerics_ == Numerics::kOfficial && rows >= kPlannedRows &&
           planned_->Has(Shape(type, outputs, rows, inputs, pitch));
  }

  /// FP32 `y = x w^T`, or added to `y`, whose rows lie `pitch` apart.
  void Multiply(const float* x, std::size_t rows, std::size_t inputs,
                const float* w, std::size_t outputs, float* y,
                std::size_t pitch, bool accumulate) {
    const float alpha = 1.0F;
    const float beta = accumulate ? 1.0F : 0.0F;
    const auto shape = Shape(GemmType::kF32, outputs, rows, inputs, pitch);
    if (planned_->Has(shape)) {
      planned_->Run(shape, w, x, beta, y, stream_);
      return;
    }
    // Row-major Y = X W^T is column-major Y^T = W X^T.
    RequireBlas(
        hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(outputs), Int(rows),
                     Int(inputs), &alpha, w, Int(inputs), x, Int(inputs), &beta,
                     y, Int(pitch)),
        "matrix product");
  }

  /// One pass of a convolution: the patches of `count` output pixels from
  /// `first` on, times `w`, into rows of `y` that lie `pitch` apart. `taps_`
  /// holds `w` in FP16 when `taps_ready`.
  void ConvolvePass(const float* x, const PatchShape& shape, std::size_t first,
                    std::size_t count, const float* w, std::size_t area,
                    std::size_t outputs, float* y, std::size_t pitch,
                    bool* taps_ready) {
    if (Plans(GemmType::kF16, outputs, count, area, pitch)) {
      if (!*taps_ready) {
        taps_.Reserve(*this, outputs * area);
        LaunchNarrowF16(w, taps_.get(), outputs * area, stream_);
        *taps_ready = true;
      }
      narrow_.Reserve(*this, count * area);
      LaunchPatchesF16(x, narrow_.get(), shape, first, count, stream_);
      planned_->Run(Shape(GemmType::kF16, outputs, count, area, pitch),
                    taps_.get(), narrow_.get(), 0.0F, y, stream_);
      return;
    }
    patches_.Reserve(*this, count * area);
    LaunchPatches(x, patches_.get(), shape, first, count, stream_);
    if (count == 1)
      LaunchGemv({w, outputs, area, Storage::kF32}, patches_.get(), y, false,
                 stream_);
    else
      Multiply(patches_.get(), count, area, w, outputs, y, pitch, false);
  }

  /// Attention of a block of queries; its first row reads `reach` keys.
  void AttendRows(const float* q, const float* k, const float* v, float* y,
                  std::size_t rows, std::size_t reach,
                  const AttentionShape& shape) {
    const std::size_t keys = shape.kv_rows;
    const std::size_t group = shape.heads / shape.kv_heads;
    const std::size_t dim = shape.dim;
    scores_.Reserve(*this, shape.heads * rows * keys);
    // Each batch takes one query head of every key head. Heads lie side by
    // side in a row, so the batch strides stay below the row pitch.
    const int pitch = Int(shape.heads * dim);
    const int kv_pitch = Int(shape.kv_heads * dim);
    const auto q_stride = static_cast<long long>(group * dim);
    const auto kv_stride = static_cast<long long>(dim);
    const auto s_stride = static_cast<long long>(group * rows * keys);
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
    const float one = 1.0F;
    const float zero = 0.0F;
    for (std::size_t g = 0; g < group; ++g)
      RequireBlas(hipblasSgemmStridedBatched(
                      blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(keys), Int(rows),
                      Int(dim), &scale, k, kv_pitch, kv_stride, q + g * dim,
                      pitch, q_stride, &zero, scores_.get() + g * rows * keys,
                      Int(keys), s_stride, Int(shape.kv_heads)),
                  "attention scores");
    LaunchSoftmax(scores_.get(), shape.heads, rows, keys, reach,
                  shape.causal ? 1 : 0, stream_);
    for (std::size_t g = 0; g < group; ++g)
      RequireBlas(hipblasSgemmStridedBatched(
                      blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, Int(dim), Int(rows),
                      Int(keys), &one, v, kv_pitch, kv_stride,
                      scores_.get() + g * rows * keys, Int(keys), s_stride,
                      &zero, y + g * dim, pitch, q_stride, Int(shape.kv_heads)),
                  "attention values");
  }

  void Convolve(const float* x, const PatchShape& shape, const float* w,
                const float* bias, std::size_t outputs, float* y) {
    const std::size_t area =
        shape.kernel.time * shape.kernel.frequency * shape.channels;
    const std::size_t pixels = shape.input.time * shape.stride.time *
                               shape.input.frequency * shape.stride.frequency;
    const std::size_t pass =
        std::min(pixels, std::max<std::size_t>(kPatchFloats / area, 2));
    bool taps_ready = false;
    for (std::size_t first = 0; first < pixels; first += pass)
      ConvolvePass(x, shape, first, std::min(pass, pixels - first), w, area,
                   outputs, y + first * outputs, outputs, &taps_ready);
    AddBias(y, pixels, outputs, bias);
  }

  /// A transposed convolution that upsamples the frequency axis only. An
  /// output bin meets the inputs at every `stride`-th tap and zeros at the
  /// others, so the bins of each phase get a product with just their taps,
  /// written straight to every `stride`-th row of `y`.
  void ConvolvePhases(const float* x, ImageShape shape, std::size_t inputs,
                      const float* w, const float* bias, std::size_t stride,
                      std::size_t outputs, float* y) {
    const std::size_t kernel_t = TransposedKernel(1);
    const std::size_t kernel_f = TransposedKernel(stride);
    const std::size_t taps = kernel_f / stride;
    const std::size_t area = kernel_t * taps * inputs;
    const std::size_t pad = (kernel_f - stride) / 2;
    const std::size_t pixels = shape.time * shape.frequency;
    const std::size_t pass =
        std::min(pixels, std::max<std::size_t>(kPatchFloats / area, 2));
    wide_.Reserve(*this, outputs * area);
    for (std::size_t bin = 0; bin < stride; ++bin) {
      const std::size_t phase = (bin + pad) % stride;
      for (std::size_t tap = 0; tap < taps; ++tap)
        LaunchCopyColumns(w + (phase + tap * stride) * inputs,
                          kernel_f * inputs, wide_.get() + tap * inputs,
                          taps * inputs, outputs * kernel_t, inputs, stream_);
      const PatchShape patch{.input = shape,
                             .stride = {1, 1},
                             .kernel = {kernel_t, taps},
                             .pad = {(kernel_t - 1) / 2, (bin + pad) / stride},
                             .channels = inputs,
                             .transposed = true};
      bool taps_ready = false;
      for (std::size_t first = 0; first < pixels; first += pass)
        ConvolvePass(x, patch, first, std::min(pass, pixels - first),
                     wide_.get(), area, outputs,
                     y + (first * stride + bin) * outputs, outputs * stride,
                     &taps_ready);
    }
    AddBias(y, pixels * stride, outputs, bias);
  }

  const Numerics numerics_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<PlannedGemm> planned_;
  Buffer wide_;
  Buffer scores_;
  Buffer patches_;
  Buffer delta_pre_;
  DeviceArray<std::uint16_t> narrow_;
  DeviceArray<std::uint16_t> taps_;
  DeviceArray<std::int32_t> rows_;
  const bool profiling_{std::getenv("ACE_MUSIC_FLASH_PROFILE") != nullptr};
  int depth_{0};
  std::map<std::string, Cost> profile_;
};

}  // namespace

std::unique_ptr<Ops> MakeHipOps(Numerics numerics) {
  return std::make_unique<HipOps>(numerics);
}

}  // namespace gufo::models::ace_music_flash::hip
