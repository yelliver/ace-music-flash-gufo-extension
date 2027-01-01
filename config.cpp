#include "config.hpp"

#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <optional>
#include <system_error>
#include <utility>

namespace gufo::models::ace_music_flash {
namespace {

std::optional<json::Value> ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return std::nullopt;
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  try {
    json::Value value = json::parse(text);
    if (value.is_object())
      return value;
  } catch (...) {
  }
  return std::nullopt;
}

struct Size {
  const char* key;
  std::size_t value;
};

/// Whether `config`, or its member `section`, holds every one of `sizes`.
template<std::size_t N>
bool Holds(const std::optional<json::Value>& config, const char* section,
           const Size (&sizes)[N]) {
  if (!config)
    return false;
  const json::Value* object =
      section == nullptr ? &*config : config->find(section);
  if (object == nullptr)
    return false;
  for (const Size& size : sizes)
    if (object->member_size(size.key, ~std::size_t{0}) != size.value)
      return false;
  return true;
}

constexpr Size kTower[] = {
    {"hidden_size", 2048},         {"intermediate_size", 6144},
    {"num_hidden_layers", 24},     {"num_attention_heads", 8},
    {"num_key_value_heads", 2},    {"head_dim", 256},
    {"linear_num_key_heads", 16},  {"linear_num_value_heads", 16},
    {"linear_key_head_dim", 128},  {"linear_value_head_dim", 128},
    {"linear_conv_kernel_dim", 4},
};
constexpr Size kTextTower[] = {
    {"hidden_size", 1024},     {"intermediate_size", 3584},
    {"num_hidden_layers", 24}, {"num_attention_heads", 8},
    {"head_dim", 256},         {"vocab_size", 248320},
};
constexpr Size kDecoder[] = {
    {"width", 128},     {"latent_channels", 128},     {"fft_size", 4096},
    {"hop_size", 480},  {"samples_per_latent", 1920}, {"chunk_frames", 128},
    {"chunk_overlap", 32},
};

}  // namespace

bool ProbeAceMusicFlash(std::string_view model_root) {
  const auto config =
      ReadJson(std::filesystem::path(model_root) / "config.json");
  return config && config->member_str("model") == "ace-music-v1-flash";
}

bool ResolveAceMusicFlash(std::string_view model_root, std::string* error) {
  const std::filesystem::path root(model_root);
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  if (!ProbeAceMusicFlash(model_root))
    return fail("not an ACE Music V1 Flash directory: " + root.string());
  for (const char* file :
       {"lm/model.safetensors", "lm/tokenizer.json",
        "lm/loop/weights.safetensors", "lm/loop/config.json",
        "dit/weights.safetensors", "dit/tokenizer/tokenizer.json",
        "decoder/weights.safetensors"}) {
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(root / file, ignored))
      return fail("missing " + (root / file).string());
  }
  constexpr Size kVocabulary[] = {{"vocab_size", 280845}};
  const auto lm = ReadJson(root / "lm" / "config.json");
  if (!Holds(lm, "text_config", kTower) ||
      !Holds(lm, "text_config", kVocabulary))
    return fail("unsupported language model: " +
                (root / "lm" / "config.json").string());
  constexpr Size kPatch[] = {{"patch_size", 1}};
  const auto dit = ReadJson(root / "dit" / "config.json");
  if (!Holds(dit, nullptr, kPatch) || !Holds(dit, "tower", kTower) ||
      !Holds(dit, "text_tower", kTextTower))
    return fail("unsupported DiT: " + (root / "dit" / "config.json").string());
  if (!Holds(ReadJson(root / "decoder" / "config.json"), nullptr, kDecoder))
    return fail("unsupported audio decoder: " +
                (root / "decoder" / "config.json").string());
  return true;
}

}  // namespace gufo::models::ace_music_flash
