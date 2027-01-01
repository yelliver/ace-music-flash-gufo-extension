#include "tokenizer.hpp"

#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <stdexcept>

namespace gufo::models::ace_music_flash {
namespace {

/// The language model's file sets offset and prefix flags on its byte-level
/// steps that gufo's reader does not accept. They change no id and no decoded
/// text, so every step gets the flags of the DiT's file.
void ClearByteLevelFlags(json::Value& step) {
  if (step.member_str("type") != "ByteLevel")
    return;
  step["trim_offsets"] = false;
  step["use_regex"] = false;
  step["add_prefix_space"] = false;
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  json::Value root = json::parse(text);
  ClearByteLevelFlags(root["decoder"]);
  std::string error;
  tokenizer_ = tokenization::QwenTokenizer::CreateFromTokenizerJson(
      root.dump(), 0, &error);
  if (!tokenizer_)
    throw std::runtime_error(path.string() + ": " + error);
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  return tokenizer_->Encode(text, {.add_bos = false,
                                   .add_eos = false,
                                   .parse_special_tokens = true});
}

std::string Tokenizer::Decode(std::span<const std::uint32_t> ids) const {
  return tokenizer_->Decode(ids);
}

TokenIds Tokenizer::StageIds() const {
  const auto single = [&](std::string_view text) {
    const std::vector<std::uint32_t> ids = Encode(text);
    if (ids.size() != 1)
      throw std::runtime_error("the tokenizer has no token " +
                               std::string(text));
    return ids.front();
  };
  const TokenIds ids{single("<|endoftext|>"), single("<|im_end|>"),
                     single("</think>"), single("<|00000|>")};
  if (single("<|32767|>") != ids.music + kMusicTokens - 1 ||
      ids.text_end >= ids.turn_end || ids.turn_end >= ids.music)
    throw std::runtime_error("the tokenizer's music tokens are out of order");
  return ids;
}

}  // namespace gufo::models::ace_music_flash
