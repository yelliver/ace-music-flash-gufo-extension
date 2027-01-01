#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_HIP_PLANNED_GEMM_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_HIP_PLANNED_GEMM_HPP_

#include <hip/hip_runtime_api.h>

#include <memory>

namespace gufo::models::ace_music_flash::hip {

/// The type of a product's weight and input; sums and results are FP32.
enum class GemmType { kF32, kBf16, kF16 };

/// Row-major `Y = X W^T + beta Y` through one fixed hipBLASLt plan per shape.
/// hipBLASLt's own first choice is several times slower on gfx1151 for most
/// shapes here, so a fixed rank in its candidate list is used instead. No
/// tuning at run time and no workspace: equal requests stay equal.
class PlannedGemm {
public:
  struct Shape {
    GemmType type;
    int outputs;
    int rows;
    int inputs;
    /// Distance between the rows of Y, at least `outputs`.
    int pitch;
    /// The candidate to use; negative takes the measured default.
    int rank{-1};
    auto operator<=>(const Shape&) const = default;
  };

  PlannedGemm();
  ~PlannedGemm();
  PlannedGemm(const PlannedGemm&) = delete;
  PlannedGemm& operator=(const PlannedGemm&) = delete;

  /// Whether `Run` can take this shape.
  [[nodiscard]] bool Has(const Shape& shape);
  /// How many candidates hipBLASLt offers, at most 32.
  [[nodiscard]] int Candidates(const Shape& shape);
  /// `w` is `[outputs][inputs]` and `x` `[rows][inputs]`. Throws without a
  /// plan.
  void Run(const Shape& shape, const void* w, const void* x, float beta,
           float* y, hipStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ace_music_flash::hip

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_HIP_PLANNED_GEMM_HPP_
