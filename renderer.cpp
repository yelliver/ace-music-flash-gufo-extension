#include "renderer.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::size_t kHidden = 2048;
constexpr std::size_t kTextHidden = 1024;
constexpr std::size_t kTextVocabulary = 248320;
constexpr std::size_t kTokenWidth = 512;
constexpr std::size_t kTokenVocabulary = 32768;
constexpr std::size_t kMarks = 4096;
constexpr std::size_t kFramesPerMark = 5;
constexpr std::size_t kSilenceRows = 10000;
constexpr std::size_t kTimeWaves = 256;

Buffer CenteredGain(Ops& ops, const Checkpoint& checkpoint,
                    const std::string& name, std::size_t width) {
  std::vector<float> gain = checkpoint.Floats(name, {width});
  for (float& value : gain)
    value += 1.0F;
  return Buffer(ops, gain);
}

}  // namespace

Renderer::Encoder::Encoder(Ops& ops, const Checkpoint& checkpoint,
                           const std::string& prefix)
    : table(ops, checkpoint, prefix + ".embed_tokens.weight", kTextVocabulary,
            kTextHidden),
      tower(ops, checkpoint, prefix + ".transformer.", kTextHidden, 3584,
            false),
      gain(CenteredGain(ops, checkpoint, prefix + ".norm.weight",
                        kTextHidden)) {}

Renderer::Projection Renderer::LoadProjection(const std::string& name,
                                              std::size_t outputs,
                                              std::size_t inputs) {
  return {Bf16Matrix(ops_, checkpoint_, name + ".weight", outputs, inputs),
          Buffer(ops_, checkpoint_.Floats(name + ".bias", {outputs}))};
}

Renderer::Renderer(Ops& ops, const std::filesystem::path& root)
    : ops_(ops),
      checkpoint_(root / "weights.safetensors"),
      prompt_encoder_(ops, checkpoint_, "prompt_encoder"),
      lyric_encoder_(ops, checkpoint_, "lyrics_encoder"),
      tower_(ops, checkpoint_, "model.transformer.", kHidden, 6144, true),
      prompt_projection_(
          LoadProjection("model.prompt_proj", kHidden, kTextHidden)),
      lyric_projection_(
          LoadProjection("model.lyric_proj", kHidden, kTextHidden)),
      source_projection_(
          LoadProjection("model.src_proj", kHidden, kLatentDim)),
      target_projection_(
          LoadProjection("model.target_proj", kHidden, kLatentDim)),
      input_projection_(LoadProjection("model.proj_in", kHidden, 4 * kHidden)),
      time_first_(LoadProjection("model.t_embed.mlp.0", kHidden, kTimeWaves)),
      time_second_(LoadProjection("model.t_embed.mlp.2", kHidden, kHidden)),
      mask_table_(ops, checkpoint_, "model.embeddings.mask_embed.weight", 2,
                  kHidden),
      mark_table_(ops, checkpoint_, "model.embeddings.time_embed.weight",
                  kMarks, kHidden),
      token_table_(ops, checkpoint_,
                   "model.embeddings.ace_music_token_embed.weight",
                   kTokenVocabulary, kTokenWidth),
      token_projection_(ops, checkpoint_,
                        "model.embeddings.ace_music_token_proj.weight", kHidden,
                        kTokenWidth),
      voice_(ops, checkpoint_.Floats("model.vocal_ref_encoder.null_token",
                                     {1, 1, kHidden})),
      final_gain_(CenteredGain(ops, checkpoint_, "model.final_norm.weight",
                               kHidden)),
      silence_(checkpoint_.Floats("silence_latents",
                                  {1, kSilenceRows, kLatentDim})) {
  // The output is flow_head(proj_out(h)), and proj_out is a transposed
  // convolution of kernel 1, whose weight is stored [input][output].
  const std::vector<float> head =
      checkpoint_.Floats("model.flow_head.weight", {kLatentDim, kHidden});
  const std::vector<float> spread =
      checkpoint_.Floats("model.proj_out.weight", {kHidden, kHidden});
  const std::vector<float> shift =
      checkpoint_.Floats("model.proj_out.bias", {kHidden});
  std::vector<float> bias =
      checkpoint_.Floats("model.flow_head.bias", {kLatentDim});
  std::vector<float> folded(kLatentDim * kHidden);
  for (std::size_t o = 0; o < kLatentDim; ++o) {
    const float* row = head.data() + o * kHidden;
    bias[o] = std::inner_product(row, row + kHidden, shift.data(), bias[o]);
    for (std::size_t i = 0; i < kHidden; ++i)
      folded[o * kHidden + i] = std::inner_product(
          row, row + kHidden, spread.data() + i * kHidden, 0.0F);
  }
  head_ = Buffer(ops, folded);
  head_bias_ = Buffer(ops, bias);
}

void Renderer::Project(const Projection& projection, const float* x,
                       std::size_t rows, float* y) {
  ops_.MatMul(x, rows, projection.weight.get(), y, false);
  ops_.AddBias(y, rows, projection.weight.get().outputs, projection.bias.get());
}

void Renderer::Encode(Encoder& encoder, std::span<const std::int32_t> ids,
                      Buffer& output) {
  if (ids.empty())
    throw std::runtime_error("an encoder text is empty");
  const std::size_t rows = ids.size();
  output.Reserve(ops_, rows * kTextHidden);
  ops_.Gather(encoder.table.get(), ids, output.get());
  for (std::size_t layer = 0; layer < kTowerLayers; ++layer) {
    LayerState& state = states_[layer];
    state.Reset(ops_);
    encoder.tower.Run(layer, output.get(), state, {.rows = rows});
  }
  ops_.RmsNorm(output.get(), encoder.gain.get(), output.get(), rows,
               kTextHidden, kNormEpsilon);
}

void Renderer::Prepare(std::span<const std::int32_t> prompt_ids,
                       std::span<const std::int32_t> lyric_ids,
                       std::span<const std::int32_t> tokens) {
  if (tokens.empty())
    throw std::runtime_error("a song needs music tokens");
  prompt_rows_ = prompt_ids.size();
  lyric_rows_ = lyric_ids.size();
  frames_ = tokens.size();
  padded_ = frames_ + frames_ % 2;
  // One row each for the absent voice reference and the time.
  const std::size_t rows = prompt_rows_ + lyric_rows_ + 2 + padded_;
  if (rows > capacity_) {
    // An allocation may throw; the next song must not trust a partial cache.
    capacity_ = 0;
    states_.clear();
    for (std::size_t layer = 0; layer < kTowerLayers; ++layer)
      states_.emplace_back(ops_, IsLinearLayer(layer), rows);
    capacity_ = rows;
  }
  Encode(prompt_encoder_, prompt_ids, prompt_);
  Encode(lyric_encoder_, lyric_ids, lyric_);
  prefix_.Reserve(ops_, (prompt_rows_ + lyric_rows_ + 1) * kHidden);
  float* prefix = prefix_.get();
  Project(prompt_projection_, prompt_.get(), prompt_rows_, prefix);
  prefix += prompt_rows_ * kHidden;
  Project(lyric_projection_, lyric_.get(), lyric_rows_, prefix);
  prefix += lyric_rows_ * kHidden;
  ops_.Copy(prefix, voice_.get(), kHidden);

  std::vector<std::int32_t> codes(tokens.begin(), tokens.end());
  codes.resize(padded_, codes.back());
  for (const std::int32_t code : codes)
    if (code < 0 || static_cast<std::size_t>(code) >= kTokenVocabulary)
      throw std::runtime_error("a music token is out of range");
  target_.Reserve(ops_, padded_ * kHidden);
  tokens_.Reserve(ops_, padded_ * kHidden);
  ops_.Gather(token_table_.get(), codes, target_.get());
  ops_.MatMul(target_.get(), padded_, token_projection_.get(), tokens_.get(),
              false);

  std::vector<float> source(padded_ * kLatentDim);
  std::vector<std::int32_t> mask(padded_);
  std::vector<std::int32_t> marks(padded_);
  for (std::size_t frame = 0; frame < padded_; ++frame) {
    std::copy_n(silence_.begin() + static_cast<std::ptrdiff_t>(
                                       frame % kSilenceRows * kLatentDim),
                kLatentDim,
                source.begin() +
                    static_cast<std::ptrdiff_t>(frame * kLatentDim));
    mask[frame] = frame < frames_ ? 1 : 0;
    marks[frame] = frame % kFramesPerMark == 0
                       ? static_cast<std::int32_t>(std::min(
                             frame / kFramesPerMark + 1, kMarks - 1))
                       : 0;
  }
  // A padding row keeps the silence through the whole solve.
  value_.Reserve(ops_, padded_ * kLatentDim);
  velocity_.Reserve(ops_, padded_ * kLatentDim);
  ops_.Upload(value_.get(), source.data(), source.size() * sizeof(float));
  mixed_.Reserve(ops_, padded_ * 4 * kHidden);
  const auto place = [&](std::size_t part) {
    ops_.CopyColumns(target_.get(), kHidden, mixed_.get() + part * kHidden,
                     4 * kHidden, padded_, kHidden);
  };
  Project(source_projection_, value_.get(), padded_, target_.get());
  place(1);
  ops_.Gather(mask_table_.get(), mask, target_.get());
  place(2);
  ops_.Gather(mark_table_.get(), marks, target_.get());
  place(3);
  packed_.Reserve(ops_, rows * kHidden);
}

void Renderer::Evaluate(float time) {
  const std::size_t prefix = prompt_rows_ + lyric_rows_ + 1;
  float* const packed = packed_.get();
  float* const time_row = packed + prefix * kHidden;
  float* const audio = time_row + kHidden;
  ops_.Copy(packed, prefix_.get(), prefix * kHidden);

  constexpr std::size_t kHalf = kTimeWaves / 2;
  std::vector<float> waves(kTimeWaves);
  const float slope = -std::log(10000.0F) / static_cast<float>(kHalf);
  for (std::size_t i = 0; i < kHalf; ++i) {
    const float angle = time * std::exp(slope * static_cast<float>(i));
    waves[i] = std::cos(angle);
    waves[kHalf + i] = std::sin(angle);
  }
  // The first audio rows serve as work space until they are written below.
  ops_.Upload(audio, waves.data(), waves.size() * sizeof(float));
  Project(time_first_, audio, 1, target_.get());
  ops_.Silu(target_.get(), kHidden);
  Project(time_second_, target_.get(), 1, time_row);

  Project(target_projection_, value_.get(), padded_, target_.get());
  ops_.CopyColumns(target_.get(), kHidden, mixed_.get(), 4 * kHidden, padded_,
                   kHidden);
  Project(input_projection_, mixed_.get(), padded_, audio);
  ops_.Add(audio, tokens_.get(), 1.0F, padded_ * kHidden);

  const std::size_t rows = prefix + 1 + padded_;
  for (std::size_t layer = 0; layer < kTowerLayers; ++layer) {
    LayerState& state = states_[layer];
    state.Reset(ops_);
    tower_.Run(layer, packed, state,
               {.rows = rows,
                .causal = false,
                .reverse = layer % 2 == 1 && IsLinearLayer(layer),
                .audio_start = prefix + 1});
  }
  ops_.RmsNorm(audio, final_gain_.get(), audio, frames_, kHidden, kNormEpsilon);
  ops_.MatMul(audio, frames_, {head_.get(), kLatentDim, kHidden, Storage::kF32},
              velocity_.get(), false);
  ops_.AddBias(velocity_.get(), frames_, kLatentDim, head_bias_.get());
}

std::vector<float> Renderer::Velocity(std::span<const float> state,
                                      float time) {
  if (frames_ == 0 || state.size() != frames_ * kLatentDim)
    throw std::runtime_error("the state does not fit the prepared song");
  ops_.Upload(value_.get(), state.data(), state.size_bytes());
  Evaluate(time);
  return Host(velocity_, state.size());
}

std::vector<float> Renderer::Solve(std::span<const float> noise, int steps,
                                   const Progress& progress) {
  if (frames_ == 0 || noise.size() != frames_ * kLatentDim || steps < 1)
    throw std::runtime_error("the noise does not fit the prepared song");
  const std::size_t count = noise.size();
  Buffer state(ops_, noise);
  const auto total = static_cast<std::size_t>(steps);
  const float step = 1.0F / static_cast<float>(steps);
  for (std::size_t index = 0; index < total; ++index) {
    if (progress && !progress(index, total))
      return {};
    const float time = 1.0F - static_cast<float>(index) * step;
    ops_.Copy(value_.get(), state.get(), count);
    Evaluate(time);
    ops_.Add(value_.get(), velocity_.get(), -0.5F * step, count);
    Evaluate(time - 0.5F * step);
    ops_.Add(state.get(), velocity_.get(), -step, count);
  }
  std::vector<float> latent = Host(state, count);
  if (progress && !progress(total, total))
    return {};
  return latent;
}

std::vector<float> Renderer::Host(const Buffer& buffer,
                                  std::size_t count) const {
  std::vector<float> values(count);
  ops_.Download(values.data(), buffer.get(), count * sizeof(float));
  return values;
}

std::vector<float> Renderer::PromptCondition() const {
  return Host(prompt_, prompt_rows_ * kTextHidden);
}

std::vector<float> Renderer::LyricCondition() const {
  return Host(lyric_, lyric_rows_ * kTextHidden);
}

}  // namespace gufo::models::ace_music_flash
