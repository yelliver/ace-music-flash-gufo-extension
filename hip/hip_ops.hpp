#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_HIP_HIP_OPS_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_HIP_HIP_OPS_HPP_

#include <memory>

#include "ops.hpp"

namespace gufo::models::ace_music_flash::hip {

/// How products of more than a few rows are computed.
enum class Numerics {
  /// As the official program on a GPU: inputs rounded to BF16 where the
  /// weights are BF16 (text encoders, DiT), and FP16 convolutions (decoder).
  /// Sums and everything else stay FP32.
  kOfficial,
  /// FP32 throughout, for the tests: a mistake cannot hide in the rounding.
  kF32,
};

/// The operators on the current HIP device, in one stream: matrix products
/// through hipBLAS, the others in kernels.hip. Throws std::runtime_error when
/// the device cannot be used.
[[nodiscard]] std::unique_ptr<Ops> MakeHipOps(
    Numerics numerics = Numerics::kOfficial);

}  // namespace gufo::models::ace_music_flash::hip

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_HIP_HIP_OPS_HPP_
