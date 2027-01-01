#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_SAMPLER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_SAMPLER_HPP_

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "language_model.hpp"

namespace gufo::models::ace_music_flash {

/// Every occurrence of a token among the last `window` ones of its stage
/// divides a positive logit by `penalty` and multiplies a negative one.
struct Sampling {
  float temperature;
  std::size_t top_k;
  float top_p;
  float penalty;
  std::size_t window;
};
inline constexpr Sampling kPlanSampling{1.0F, 30, 0.9F, 1.0F, 0};
inline constexpr Sampling kScoreSampling{0.7F, 30, 0.9F, 1.005F, 100};
inline constexpr Sampling kMusicSampling{1.0F, 100, 0.95F, 1.2F, 50};

struct Candidate {
  std::uint32_t token;
  float probability;
};

/// The tokens that can be drawn, most likely first. `logits` holds the ids of
/// `ranges` in turn; the ranges are ascending. Ties keep the lowest ids.
[[nodiscard]] std::vector<Candidate> Candidates(
    std::vector<float> logits, std::span<const TokenRange> ranges,
    std::span<const std::uint32_t> history, const Sampling& sampling);

[[nodiscard]] std::uint32_t Draw(std::span<const Candidate> candidates,
                                 std::mt19937_64& generator);

/// The noise `[frames][128]` that the official code draws for `seed`: MLX's
/// Threefry generator.
[[nodiscard]] std::vector<float> SeededNoise(std::size_t frames,
                                             std::uint64_t seed);

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_SAMPLER_HPP_
