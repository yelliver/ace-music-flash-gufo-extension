#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "song.hpp"

namespace gufo::models::ace_music_flash {

/// A Qwen3.5 tokenizer.json, read by gufo's Qwen tokenizer.
class Tokenizer final : public TextCodec {
public:
  /// Throws std::runtime_error when the file cannot be used.
  explicit Tokenizer(const std::filesystem::path& path);

  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::string_view text) const override;
  [[nodiscard]] std::string Decode(
      std::span<const std::uint32_t> ids) const override;
  /// The ids of the language model's stages.
  [[nodiscard]] TokenIds StageIds() const;

private:
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_
