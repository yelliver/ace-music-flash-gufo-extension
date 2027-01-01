#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "song.hpp"

namespace gufo::models::ace_music_flash {

/// The byte-level BPE of a Qwen3.5 tokenizer.json, with the ids of Hugging
/// Face `tokenizers`: added tokens are matched first, and the text between
/// them is normalized to NFC, split into words and merged.
class Tokenizer final : public TextCodec {
public:
  /// Throws std::runtime_error when the file cannot be used.
  explicit Tokenizer(const std::filesystem::path& path);

  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::string_view text) const override;
  /// The bytes of the tokens; added tokens are spelled out.
  [[nodiscard]] std::string Decode(
      std::span<const std::uint32_t> ids) const override;
  /// The ids of the language model's stages.
  [[nodiscard]] TokenIds StageIds() const;

private:
  struct Merge {
    std::uint32_t rank;
    std::uint32_t token;
  };
  struct Hash {
    using is_transparent = void;
    std::size_t operator()(std::string_view text) const {
      return std::hash<std::string_view>{}(text);
    }
  };

  void EncodeText(std::string_view text,
                  std::vector<std::uint32_t>* output) const;
  void EncodeWord(std::string_view word,
                  std::vector<std::uint32_t>* output) const;

  /// Whether a word may hold combining marks; the two files differ in it.
  bool marks_in_words_{false};
  std::array<std::uint32_t, 256> byte_tokens_{};
  /// Keyed by the left token in the high and the right in the low 32 bits.
  std::unordered_map<std::uint64_t, Merge> merges_;
  std::unordered_map<std::string, std::uint32_t, Hash, std::equal_to<>> added_;
  std::size_t longest_added_{0};
  /// What each id decodes to.
  std::vector<std::string> bytes_;
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_TOKENIZER_HPP_
