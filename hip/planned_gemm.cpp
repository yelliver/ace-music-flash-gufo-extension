#include "hip/planned_gemm.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace gufo::models::ace_music_flash::hip {
namespace {

void Require(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("ACE Music " + std::string(operation) +
                             ": hipBLASLt status " +
                             std::to_string(static_cast<int>(status)));
}

hipDataType DataType(GemmType type) {
  switch (type) {
  case GemmType::kBf16:
    return HIP_R_16BF;
  case GemmType::kF16:
    return HIP_R_16F;
  default:
    return HIP_R_32F;
  }
}

/// The ranks measured on gfx1151 with ace_music_flash_gemm_bench, 2027-01-01:
/// FP32 in YuE2's decoder (a 112x64 macro tile); BF16 with an FP32 result,
/// rank 4 winning every DiT shape there; FP16 in this decoder's convolutions,
/// rank 6 winning six of the seven shapes there and the wide 512-output
/// convolution (4608 inputs) preferring rank 5, 1.06 ms against 2.45 ms.
/// The order of the candidates belongs to one hipBLASLt release: run
/// ace_music_flash_gemm_bench again after an update.
int DefaultRank(const PlannedGemm::Shape& shape, int count) {
  constexpr int kF32Rank = 29;
  if (shape.type == GemmType::kF32)
    return count > kF32Rank ? kF32Rank : -1;
  if (shape.type == GemmType::kF16)
    return std::min(shape.outputs == 512 ? 5 : 6, count - 1);
  return std::min(shape.outputs < 256 ? 5 : 4, count - 1);
}

struct Plan {
  hipblasLtMatrixLayout_t w{};
  hipblasLtMatrixLayout_t x{};
  hipblasLtMatrixLayout_t y{};
  hipblasLtMatmulAlgo_t algorithm{};
  int count{0};
  bool usable{false};
  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() {
    for (auto layout : {y, x, w})
      if (layout != nullptr)
        (void)hipblasLtMatrixLayoutDestroy(layout);
  }
};

}  // namespace

struct PlannedGemm::Impl {
  Impl() {
    try {
      Require(hipblasLtCreate(&handle), "hipblasLtCreate");
      Require(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              "hipblasLtMatmulDescCreate");
      const hipblasOperation_t transpose = HIPBLAS_OP_T;
      Require(
          hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                          &transpose, sizeof(transpose)),
          "hipblasLtMatmulDescSetAttribute");
    } catch (...) {
      Destroy();
      throw;
    }
  }
  ~Impl() { Destroy(); }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  void Destroy() noexcept {
    plans.clear();
    if (desc != nullptr)
      (void)hipblasLtMatmulDescDestroy(desc);
    if (handle != nullptr)
      (void)hipblasLtDestroy(handle);
  }

  const Plan& Resolve(const Shape& shape) {
    if (const auto found = plans.find(shape); found != plans.end())
      return *found->second;
    // Songs differ in their row counts; a long-lived server must not keep
    // the plans of all of them.
    constexpr std::size_t kMaxPlans = 512;
    if (plans.size() >= kMaxPlans)
      plans.clear();
    auto plan = std::make_unique<Plan>();
    // Column-major: the rows of a row-major matrix are columns here.
    const hipDataType type = DataType(shape.type);
    Require(hipblasLtMatrixLayoutCreate(&plan->w, type, shape.inputs,
                                        shape.outputs, shape.inputs),
            "hipblasLtMatrixLayoutCreate");
    Require(hipblasLtMatrixLayoutCreate(&plan->x, type, shape.inputs,
                                        shape.rows, shape.inputs),
            "hipblasLtMatrixLayoutCreate");
    Require(hipblasLtMatrixLayoutCreate(&plan->y, HIP_R_32F, shape.outputs,
                                        shape.rows, shape.pitch),
            "hipblasLtMatrixLayoutCreate");
    hipblasLtMatmulPreference_t preference{};
    Require(hipblasLtMatmulPreferenceCreate(&preference),
            "hipblasLtMatmulPreferenceCreate");
    const std::size_t workspace = 0;
    const auto limited = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
        sizeof(workspace));
    std::array<hipblasLtMatmulHeuristicResult_t, 32> candidates{};
    // A longer request can reorder the list, and the BF16 ranks were measured
    // on 16.
    const int wanted = shape.type == GemmType::kF32 ? 32 : 16;
    const auto status = hipblasLtMatmulAlgoGetHeuristic(
        handle, desc, plan->w, plan->x, plan->y, plan->y, preference, wanted,
        candidates.data(), &plan->count);
    (void)hipblasLtMatmulPreferenceDestroy(preference);
    Require(limited, "hipblasLtMatmulPreferenceSetAttribute");
    if (status != HIPBLAS_STATUS_SUCCESS)
      plan->count = 0;
    const int rank =
        shape.rank >= 0 ? shape.rank : DefaultRank(shape, plan->count);
    if (rank >= 0 && rank < plan->count) {
      const auto& selected = candidates[static_cast<std::size_t>(rank)];
      plan->usable = selected.state == HIPBLAS_STATUS_SUCCESS &&
                     selected.workspaceSize == 0;
      plan->algorithm = selected.algo;
    }
    return *plans.emplace(shape, std::move(plan)).first->second;
  }

  hipblasLtHandle_t handle{nullptr};
  hipblasLtMatmulDesc_t desc{nullptr};
  std::map<Shape, std::unique_ptr<Plan>> plans;
};

PlannedGemm::PlannedGemm() : impl_(std::make_unique<Impl>()) {}
PlannedGemm::~PlannedGemm() = default;

bool PlannedGemm::Has(const Shape& shape) {
  return impl_->Resolve(shape).usable;
}

int PlannedGemm::Candidates(const Shape& shape) {
  return impl_->Resolve(shape).count;
}

void PlannedGemm::Run(const Shape& shape, const void* w, const void* x,
                      float beta, float* y, hipStream_t stream) {
  const Plan& plan = impl_->Resolve(shape);
  if (!plan.usable)
    throw std::runtime_error("ACE Music product: no hipBLASLt plan");
  const float alpha = 1.0F;
  Require(hipblasLtMatmul(impl_->handle, impl_->desc, &alpha, w, plan.w, x,
                          plan.x, &beta, y, plan.y, y, plan.y, &plan.algorithm,
                          nullptr, 0, stream),
          "hipblasLtMatmul");
}

}  // namespace gufo::models::ace_music_flash::hip
