#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/device_probe.hpp>
#include <gufo/ext/experimental/audio_generation.hpp>
#include <gufo/ext/generated/ace_music_flash_constants.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/memory_need.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/safetensors.hpp>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "config.hpp"
#include "decoder.hpp"
#include "hip/hip_ops.hpp"
#include "language_model.hpp"
#include "protocol.hpp"
#include "renderer.hpp"
#include "request.hpp"
#include "song.hpp"
#include "tokenizer.hpp"

namespace gufo::models::ace_music_flash {
namespace {

namespace experimental = ext::experimental;

/// The device-global use in MiB, or a negative value when the runtime does
/// not answer. gufo logs it once at the load; a request reports it beside
/// its telemetry, which a separate process cannot read on Windows.
double DeviceUsedMib() {
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess)
    return -1.0;
  return static_cast<double>((total - free) / (1024 * 1024));
}

/// The floats `PackBf16` holds for an `[outputs][inputs]` matrix: the packed
/// words, the row bases and the escape bounds. The escapes the few too-small
/// values keep beside their row are not counted.
constexpr std::uint64_t PackedFloats(std::size_t inputs,
                                     std::size_t outputs) {
  return outputs * (inputs / 8 * 3 + 3) + 2;
}

/// The caps Run encodes the condition texts at, and the shapes that bound
/// the need: the language model's prompt chunk, the text width of the
/// renderer, the DiT's and the encoders' intermediate widths, and the rows
/// of one attention pass. They mirror the constants of those files.
constexpr std::size_t kMaxPromptRows = 512;
constexpr std::size_t kMaxLyricRows = 2048;
constexpr std::size_t kLmChunk = 512;
constexpr std::size_t kTextHidden = 1024;
constexpr std::size_t kDiTIntermediate = 6144;
constexpr std::size_t kEncoderIntermediate = 3584;
constexpr std::size_t kQueryRows = 1024;
/// The song a default request is taken to make. The model picks the length
/// itself when the request gives none, so these are assumptions.
constexpr double kUsualSeconds = 240.0;
constexpr std::size_t kUsualPromptRows = 128;
constexpr std::size_t kUsualLyricRows = 512;

std::uint64_t Elements(std::span<const std::uint64_t> shape) {
  std::uint64_t elements = 1;
  for (const std::uint64_t dimension : shape)
    elements *= dimension;
  return elements;
}

/// The tower matrices the language model packs to 12 bits and the DiT and
/// the encoders keep in BF16.
constexpr std::array<std::string_view, 12> kMatrixNames = {
    "mlp.gate_proj.weight",  "mlp.up_proj.weight",
    "mlp.down_proj.weight",  "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight", "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight",      "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",      "self_attn.o_proj.weight"};

/// The DiT's BF16 tables and projections outside the tower.
constexpr std::array<std::string_view, 11> kDiTProjections = {
    "model.prompt_proj.weight",
    "model.lyric_proj.weight",
    "model.src_proj.weight",
    "model.target_proj.weight",
    "model.proj_in.weight",
    "model.t_embed.mlp.0.weight",
    "model.t_embed.mlp.2.weight",
    "model.embeddings.mask_embed.weight",
    "model.embeddings.time_embed.weight",
    "model.embeddings.ace_music_token_embed.weight",
    "model.embeddings.ace_music_token_proj.weight"};

bool IsTowerMatrix(std::string_view name) {
  return std::ranges::any_of(kMatrixNames, [name](std::string_view suffix) {
    return name.ends_with(suffix);
  });
}

bool IsDiTProjection(std::string_view name) {
  return std::ranges::find(kDiTProjections, name) != kDiTProjections.end();
}

/// Reads a safetensors file's tensor header, without its payload.
std::optional<safetensors::Header> ReadHeader(
    const std::filesystem::path& path) {
  const std::uint64_t file_size = std::filesystem::file_size(path);
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return std::nullopt;
  std::array<std::byte, safetensors::kLengthBytes> prefix{};
  input.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
  if (!input)
    return std::nullopt;
  const std::uint64_t length = safetensors::HeaderLength(prefix, file_size);
  std::vector<std::byte> header(length);
  input.read(reinterpret_cast<char*>(header.data()), header.size());
  if (!input)
    return std::nullopt;
  return safetensors::ParseHeader(header, file_size);
}

/// Reports what the load will hold, and what a default request takes on top. Files that cannot be used are left to the load,
/// which gives the reason. The weights follow the checkpoint headers with
/// the loaders' own rules: the language model's tower packs its matrices,
/// the BF16 tables and projections stay in BF16, and everything else
/// widens to FP32. The buffers are the load's own. A longer song than
/// kUsualSeconds takes more than announced.
void AnnounceNeed(const std::filesystem::path& root) {
  try {
    std::uint64_t weights = 0;
    const auto language = ReadHeader(root / "lm" / "model.safetensors");
    if (!language)
      return;
    for (const auto& tensor : language->tensors) {
      const std::uint64_t elements = Elements(tensor.shape);
      if (tensor.name == "model.language_model.embed_tokens.weight")
        weights += elements * 2;  // the Bf16Matrix table
      else if (tensor.shape.size() == 2 &&
               tensor.name.find(".layers.") != std::string::npos &&
               IsTowerMatrix(tensor.name))
        weights += PackedFloats(tensor.shape[1], tensor.shape[0]) * 4;
      else
        weights += elements * 4;  // Floats widens to FP32
    }
    const auto loop = ReadHeader(root / "lm" / "loop" / "weights.safetensors");
    if (!loop)
      return;
    for (const auto& tensor : loop->tensors)
      weights += tensor.name == "projection.weight"
                     ? Elements(tensor.shape) * 2
                     : Elements(tensor.shape) * 4;
    const auto acoustic = ReadHeader(root / "dit" / "weights.safetensors");
    if (!acoustic)
      return;
    for (const auto& tensor : acoustic->tensors) {
      const std::string_view name = tensor.name;
      // The silence stays on the host, the refiner scales are host scalars,
      // and the output head folds into the two buffers the load counts.
      if (name == "silence_latents" || name.ends_with("refiner_scale") ||
          name == "model.flow_head.weight" ||
          name == "model.flow_head.bias" || name == "model.proj_out.weight" ||
          name == "model.proj_out.bias")
        continue;
      const std::uint64_t elements = Elements(tensor.shape);
      if (name.ends_with(".embed_tokens.weight") || IsDiTProjection(name) ||
          (name.find(".transformer.layers.") != std::string::npos &&
           IsTowerMatrix(name)))
        weights += elements * 2;  // the Bf16Matrix weights
      else
        weights += elements * 4;
    }
    const auto decoder = ReadHeader(root / "decoder" / "weights.safetensors");
    if (!decoder)
      return;
    for (const auto& tensor : decoder->tensors)
      weights += Elements(tensor.shape) * 4;  // the decoder keeps FP32

    // The language model's visits: layers 0-7, 8-15 the Runner's default
    // depth of 2 times, 16-23. One linear visit and one full visit at the
    // model's context are what they remember.
    std::size_t linear = 0, attention = 0;
    const auto visit = [&](std::size_t layer) {
      if (IsLinearLayer(layer))
        ++linear;
      else
        ++attention;
    };
    for (std::size_t layer = 0; layer < 8; ++layer)
      visit(layer);
    for (std::size_t pass = 0; pass < 2; ++pass)
      for (std::size_t layer = 8; layer < 16; ++layer)
        visit(layer);
    for (std::size_t layer = 16; layer < kTowerLayers; ++layer)
      visit(layer);
    const std::size_t context = LanguageModel::kContext;
    const std::size_t kv = kKvHeads * kHeadDim;
    const std::uint64_t linear_state =
        (kConvHistory * 3 * kLinearWidth +
         kLinearHeads * kLinearDim * kLinearDim) *
        sizeof(float);
    const std::uint64_t attention_state =
        static_cast<std::uint64_t>(2) * context * kv * sizeof(float);
    // The load's buffers: the loop's first positions, the visits' memories,
    // the language model's chunk buffers, and the DiT's folded output head.
    const std::uint64_t buffers =
        context * LanguageModel::kHidden * sizeof(float) +
        linear * linear_state + attention * attention_state +
        2 * kLmChunk * LanguageModel::kHidden * sizeof(float) +
        LanguageModel::kHidden * sizeof(float) +
        (kLatentDim * LanguageModel::kHidden + kLatentDim) * sizeof(float);

    // The peak of a default request. The renderer's song buffers and the
    // layer states of its tower at every row of prompt, lyrics and song.
    const std::size_t frames =
        static_cast<std::size_t>(kUsualSeconds * kTokensPerSecond);
    const std::size_t padded = frames + frames % 2;
    const std::size_t rows = kUsualPromptRows + kUsualLyricRows + 2 + padded;
    std::size_t song_linear = 0, song_attention = 0;
    for (std::size_t layer = 0; layer < kTowerLayers; ++layer) {
      if (IsLinearLayer(layer))
        ++song_linear;
      else
        ++song_attention;
    }
    const std::uint64_t song =
        (static_cast<std::uint64_t>(kUsualPromptRows) * kTextHidden +
         kUsualLyricRows * kTextHidden +
         (kUsualPromptRows + kUsualLyricRows + 1) * LanguageModel::kHidden +
         2 * padded * LanguageModel::kHidden +
         2 * padded * kLatentDim + frames * kLatentDim +
         padded * 4 * LanguageModel::kHidden +
         rows * LanguageModel::kHidden) *
        sizeof(float);
    // One tower's work space at `rows` rows.
    const auto tower = [](std::size_t tower_rows, std::size_t hidden,
                          std::size_t intermediate) {
      return static_cast<std::uint64_t>(tower_rows) *
             (2 * hidden + std::max(hidden, kLinearWidth) +
              2 * std::max(3 * kLinearWidth, intermediate) +
              2 * kLinearWidth + 2 * kLinearHeads) *
             sizeof(float);
    };
    // The shared operator scratch, each buffer at its largest consumer: the
    // attention scores of one query block over the song, the FP16 taps of the
    // decoder's first convolution, the FP16 image of its last one, the widest
    // widened matrix or phase, the decoder's two images at the last stage's
    // {512, 2048} x 128 output with the shortcut at half of one, and the delta rule's four factors per row and
    // head.
    constexpr std::size_t kLastImage = std::size_t{512} * 2048 * 128;
    const std::uint64_t scratch =
        kHeads * std::min(kQueryRows, rows) * rows * sizeof(float) +
        2048 * 9 * 1024 * sizeof(std::uint16_t) +
        std::max({padded * 4 * LanguageModel::kHidden, rows * kDiTIntermediate,
                  kLastImage}) *
            sizeof(std::uint16_t) +
        std::max(2048U * 4 * LanguageModel::kHidden,
                 3 * kLinearWidth * LanguageModel::kHidden) *
            sizeof(float) +
        (2 * kLastImage + kLastImage / 2 + 128 * 8 * 2 * 1024) *
            sizeof(float) +
        static_cast<std::uint64_t>(rows) * kLinearHeads * 4 * sizeof(float);
    const std::uint64_t later =
        song_linear * linear_state +
        static_cast<std::uint64_t>(song_attention) * rows * kv * 2 *
            sizeof(float) +
        song + tower(rows, LanguageModel::kHidden, kDiTIntermediate) +
        tower(kUsualPromptRows, kTextHidden, kEncoderIntermediate) +
        tower(kUsualLyricRows, kTextHidden, kEncoderIntermediate) +
        tower(kLmChunk, LanguageModel::kHidden, kDiTIntermediate) +
        LanguageModel::kVocabulary * sizeof(float) + scratch;
    ext::AnnounceNeed({.weight_bytes = weights,
                       .buffer_bytes = buffers,
                       .later_bytes = later});
  } catch (const std::exception&) {
    // The load reports the reason.
  }
}

class LoopedModel final : public TokenModel {
public:
  explicit LoopedModel(LanguageModel& model) : model_(model) {}
  void Reset() override { model_.Reset(); }
  void Append(std::span<const std::int32_t> ids) override {
    model_.Append(ids);
  }
  std::vector<float> Score(std::span<const TokenRange> ranges) override {
    return model_.Score(ranges);
  }
  std::size_t context() const override { return model_.context(); }

private:
  LanguageModel& model_;
};

std::vector<std::int32_t> Signed(const std::vector<std::uint32_t>& ids,
                                 std::size_t limit) {
  return {ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(
                                         std::min(ids.size(), limit))};
}

class Runner final : public experimental::AudioGenerationRunner {
public:
  explicit Runner(const std::filesystem::path& root)
      : text_(root / "lm" / "tokenizer.json"),
        condition_text_(root / "dit" / "tokenizer" / "tokenizer.json"),
        ids_(text_.StageIds()),
        ops_(hip::MakeHipOps()),
        model_(*ops_, root / "lm"),
        renderer_(*ops_, root / "dit"),
        decoder_(*ops_, root / "decoder") {}

  experimental::AudioGenerationCapabilities Capabilities() const override {
    return ace_music_flash::Capabilities();
  }
  bool ValidateRequest(const experimental::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    SongRequest song;
    int steps = 0;
    return MapRequest(request, &song, &steps, field, error);
  }
  std::uint32_t SampleRate() const override {
    return AudioDecoder::kSampleRate;
  }
  std::string ModelId() const override { return "ace-music-v1-flash"; }
  /// True after a failure left the device unusable; gufo then stops sending
  /// work and shuts the server down.
  bool DeviceLost() const override { return device_lost_.load(); }

  bool Generate(const experimental::AudioGenerationRequest& request,
                const ext::CancellationCheck& is_cancelled,
                const experimental::MediaProgress& progress,
                experimental::AudioGenerationResult* result,
                std::string* error) override {
    try {
      if (Run(request, is_cancelled, progress, result, error))
        return true;
      if (error->empty())
        *error = "cancelled";
    } catch (const std::exception& exception) {
      *error = exception.what();
      // Any failure may come from a lost device; its message does not say.
      if (!probe_.WaitUsable(std::chrono::seconds(5), "ace_music_flash"))
        device_lost_ = true;
    }
    return false;
  }

private:
  bool Run(const experimental::AudioGenerationRequest& request,
           const ext::CancellationCheck& is_cancelled,
           const experimental::MediaProgress& progress,
           experimental::AudioGenerationResult* result, std::string* error) {
    error->clear();
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    SongRequest wanted;
    int steps = 0;
    if (!MapRequest(request, &wanted, &steps, nullptr, error))
      return false;
    if (!request.seed)
      wanted.seed = std::random_device{}();
    result->seed = wanted.seed;
    const auto report = [&](std::string_view phase, std::size_t done,
                            std::size_t total) {
      return !(is_cancelled && is_cancelled()) &&
             (!progress || progress(phase, done, total));
    };
    auto mark = Clock::now();
    json::Value telemetry = json::Value::object();
    const auto lap = [&](const char* name) {
      const auto now = Clock::now();
      if (const std::string profile = ops_->TakeProfile(); !profile.empty())
        telemetry[std::string(name) + "_profile"] = json::parse(profile);
      telemetry[name] =
          std::chrono::duration<double, std::milli>(now - mark).count();
      mark = now;
    };

    LoopedModel looped(model_);
    SongWriter writer(looped, text_, ids_);
    const auto song = writer.Write(
        wanted, [&](std::string_view stage, std::size_t tokens) {
          return report(stage, tokens, 0);
        });
    if (!song)
      return false;
    lap("language_model_ms");
    telemetry["plan"] = song->plan;
    telemetry["music_tokens"] = song->tokens.size();
    result->score = song->score;
    result->score_format = song->score.empty() ? "" : "abc";
    result->finish = song->truncated
                         ? experimental::AudioGenerationFinish::kTruncated
                         : experimental::AudioGenerationFinish::kComplete;
    if (!wanted.plan_only) {
      renderer_.Prepare(
          Signed(condition_text_.Encode(PromptText(song->condition)),
                 kMaxPromptRows),
          Signed(condition_text_.Encode(LyricText(song->condition)),
                 kMaxLyricRows),
          song->tokens);
      const std::vector<float> latent = renderer_.Solve(
          SeededNoise(song->tokens.size(), wanted.seed), steps,
          [&](std::size_t done, std::size_t total) {
            return report("acoustic", done, total);
          });
      if (latent.empty())
        return false;
      lap("acoustic_ms");
      result->audio.samples = decoder_.Decode(
          latent, [&](std::size_t done, std::size_t total) {
            return report("decode", done, total);
          });
      if (result->audio.samples.empty())
        return false;
      for (float& sample : result->audio.samples)
        sample = std::clamp(sample, -1.0F, 1.0F);
      result->audio.sample_rate = SampleRate();
      result->audio.channels = 2;
      lap("decode_ms");
    }
    const double used_mib = DeviceUsedMib();
    if (used_mib >= 0.0)
      telemetry["device_used_mib"] = used_mib;
    telemetry["total_ms"] =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    result->telemetry_json = telemetry.dump();
    return true;
  }

  Tokenizer text_;
  Tokenizer condition_text_;
  TokenIds ids_;
  std::unique_ptr<Ops> ops_;
  LanguageModel model_;
  Renderer renderer_;
  AudioDecoder decoder_;
  ext::DeviceProbe probe_;
  std::atomic<bool> device_lost_{false};
};

std::unique_ptr<experimental::AudioGenerationRunner> CreateRunner(
    const experimental::AudioGenerationRunnerOptions& options,
    std::string* error) {
  if (!ResolveAceMusicFlash(options.model_root, error))
    return nullptr;
  AnnounceNeed(options.model_root);
  try {
    return std::make_unique<Runner>(options.model_root);
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = exception.what();
    return nullptr;
  }
}

}  // namespace
}  // namespace gufo::models::ace_music_flash

void ace_music_flash_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_ace_music_flash::
                           kProvider_ace_music_flash);
  using namespace gufo::models::ace_music_flash;
  gufo::ext::experimental::RegisterAudioGenerationProvider({
      .id = "ace-music-flash",
      .probe = &ProbeAceMusicFlash,
      .resolve = &ResolveAceMusicFlash,
      .create = &CreateRunner,
  });
}
