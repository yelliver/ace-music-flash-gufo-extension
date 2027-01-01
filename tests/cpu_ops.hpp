#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_TESTS_CPU_OPS_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_TESTS_CPU_OPS_HPP_

#include <memory>

#include "ops.hpp"

namespace gufo::models::ace_music_flash {

/// The operators written out plainly on the host: the reference the GPU
/// operators are tested against, and what the oracle tests run on a machine
/// without a GPU.
[[nodiscard]] std::unique_ptr<Ops> MakeCpuOps();

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_TESTS_CPU_OPS_HPP_
