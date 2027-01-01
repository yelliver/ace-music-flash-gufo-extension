#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_LANGUAGE_MODEL_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_LANGUAGE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "checkpoint.hpp"
#include "ops.hpp"
#include "tower.hpp"

namespace gufo::models::ace_music_flash {

/// A run of consecutive token ids.
struct TokenRange {
  std::uint32_t first;
  std::uint32_t count;
};

/// Rows `[0, rows)` of `torch.randn(24576, width)` on a CPU generator seeded
/// with 42, over sqrt(width): the loop's first state, which the checkpoint
/// leaves to its reader.
[[nodiscard]] std::vector<float> InitialLoopState(std::size_t rows,
                                                  std::size_t width);

/// The looped Qwen3.5 2B: layers 0-7, layers 8-15 `depth` times, 16-23.
class LanguageModel {
public:
  static constexpr std::size_t kHidden = 2048;
  static constexpr std::size_t kVocabulary = 280845;
  static constexpr std::size_t kContext = 24576;

  /// `root` holds model.safetensors and loop/. `context` bounds a sequence.
  LanguageModel(Ops& ops, const std::filesystem::path& root,
                std::size_t depth = 2, std::size_t context = kContext);

  /// Starts a new sequence.
  void Reset();
  /// Appends `ids` and leaves the hidden state of the last one for `Score`.
  void Append(std::span<const std::int32_t> ids);
  /// The logits after the last token, for the ids of `ranges` in turn.
  [[nodiscard]] std::vector<float> Score(std::span<const TokenRange> ranges);

  [[nodiscard]] std::size_t position() const { return position_; }
  [[nodiscard]] std::size_t context() const { return context_; }

private:
  void Forward(std::span<const std::int32_t> ids);

  Ops& ops_;
  Checkpoint checkpoint_;
  std::size_t context_;
  Bf16Matrix table_;
  Tower tower_;
  Buffer gain_;
  Bf16Matrix projection_;
  Buffer scale_;
  Buffer decay_;
  Buffer initial_;
  float epsilon_{0.0F};
  /// The physical layer behind each visit, and that visit's state.
  std::vector<std::size_t> visits_;
  std::vector<LayerState> states_;
  Buffer hidden_;
  Buffer write_;
  Buffer last_;
  Buffer logits_;
  std::size_t position_{0};
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_LANGUAGE_MODEL_HPP_
