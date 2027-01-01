#include "language_model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::size_t kCoreFirst = 8;
constexpr std::size_t kCoreEnd = 16;
/// Prompt rows per forward; bounds the work space.
constexpr std::size_t kChunk = 512;

/// The epsilon of orthogonal injection, or 0 for plain addition.
float InjectionEpsilon(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return 0.0F;
  const json::Value config =
      json::parse(std::string((std::istreambuf_iterator<char>(input)),
                              std::istreambuf_iterator<char>()));
  if (config.member_str("injection") != "orthoinj")
    return 0.0F;
  const double epsilon = config.member_double("ortho_eps");
  if (!std::isfinite(epsilon) || epsilon <= 0.0)
    throw std::runtime_error(path.string() + ": bad ortho_eps");
  return static_cast<float>(epsilon);
}

}  // namespace

std::vector<float> InitialLoopState(std::size_t rows, std::size_t width) {
  // PyTorch fills the tensor with uniforms, then turns each 16 values into
  // normals: the first eight give the radii, the last eight the angles.
  constexpr std::size_t kGroup = 16;
  std::mt19937 generator(42);
  std::vector<float> values(rows * width);
  const float norm = 1.0F / std::sqrt(static_cast<float>(width));
  for (std::size_t base = 0; base + kGroup <= values.size(); base += kGroup) {
    float uniform[kGroup];
    for (float& value : uniform)
      value = static_cast<float>(generator() & 0xFFFFFFU) * 0x1p-24F;
    for (std::size_t i = 0; i < kGroup / 2; ++i) {
      const float radius = std::sqrt(-2.0F * std::log(1.0F - uniform[i]));
      const float angle =
          2.0F * std::numbers::pi_v<float> * uniform[i + kGroup / 2];
      values[base + i] = radius * std::cos(angle) * norm;
      values[base + i + kGroup / 2] = radius * std::sin(angle) * norm;
    }
  }
  return values;
}

LanguageModel::LanguageModel(Ops& ops, const std::filesystem::path& root,
                             std::size_t depth, std::size_t context)
    : ops_(ops),
      checkpoint_(root / "model.safetensors"),
      context_(std::min(context, kContext)),
      table_(ops, checkpoint_, "model.language_model.embed_tokens.weight",
             kVocabulary, kHidden),
      tower_(ops, checkpoint_, "model.language_model.", kHidden, 6144, false,
             true) {
  std::vector<float> gain =
      checkpoint_.Floats("model.language_model.norm.weight", {kHidden});
  for (float& value : gain)
    value += 1.0F;
  gain_ = Buffer(ops, gain);

  const Checkpoint loop(root / "loop" / "weights.safetensors");
  projection_ = Bf16Matrix(ops, loop, "projection.weight", kHidden, kHidden);
  std::vector<float> scale = loop.Floats("dt_bias", {kHidden});
  std::vector<float> decay = loop.Floats("log_a", {kHidden});
  for (std::size_t i = 0; i < kHidden; ++i) {
    scale[i] = std::log1p(std::exp(scale[i]));
    decay[i] = std::exp(-scale[i] * std::exp(decay[i]));
  }
  scale_ = Buffer(ops, scale);
  decay_ = Buffer(ops, decay);
  epsilon_ = InjectionEpsilon(root / "loop" / "config.json");
  initial_ = Buffer(ops, InitialLoopState(context_, kHidden));

  if (depth < 1 || depth > 3)
    throw std::runtime_error("the loop depth must be 1, 2 or 3");
  for (std::size_t layer = 0; layer < kCoreFirst; ++layer)
    visits_.push_back(layer);
  for (std::size_t pass = 0; pass < depth; ++pass)
    for (std::size_t layer = kCoreFirst; layer < kCoreEnd; ++layer)
      visits_.push_back(layer);
  for (std::size_t layer = kCoreEnd; layer < kTowerLayers; ++layer)
    visits_.push_back(layer);
  states_.reserve(visits_.size());
  for (const std::size_t layer : visits_)
    states_.emplace_back(ops, IsLinearLayer(layer), context_);

  hidden_ = Buffer(ops, kChunk * kHidden);
  write_ = Buffer(ops, kChunk * kHidden);
  last_ = Buffer(ops, kHidden);
}

void LanguageModel::Reset() {
  position_ = 0;
  for (const LayerState& state : states_)
    state.Reset(ops_);
}

void LanguageModel::Append(std::span<const std::int32_t> ids) {
  if (ids.empty() || ids.size() > context_ - position_)
    throw std::runtime_error("the language model's context is full");
  for (; !ids.empty(); ids = ids.subspan(std::min(kChunk, ids.size())))
    Forward(ids.first(std::min(kChunk, ids.size())));
}

void LanguageModel::Forward(std::span<const std::int32_t> ids) {
  const std::size_t rows = ids.size();
  float* const hidden = hidden_.get();
  ops_.Gather(table_.get(), ids, hidden);
  for (std::size_t visit = 0; visit < visits_.size(); ++visit) {
    const std::size_t layer = visits_[visit];
    if (layer == kCoreFirst) {
      const float* state = hidden;
      if (visit == kCoreFirst) {
        ops_.MatMul(hidden, rows, projection_.get(), write_.get(), false);
        ops_.ScaleColumns(write_.get(), scale_.get(), write_.get(), rows,
                          kHidden);
        state = initial_.get() + position_ * kHidden;
      }
      ops_.Inject(state, decay_.get(), write_.get(), epsilon_, hidden, rows,
                  kHidden);
    }
    tower_.Run(layer, hidden, states_[visit],
               {.rows = rows, .past = position_});
  }
  ops_.RmsNorm(hidden + (rows - 1) * kHidden, gain_.get(), last_.get(), 1,
               kHidden, kNormEpsilon);
  position_ += rows;
}

std::vector<float> LanguageModel::Score(std::span<const TokenRange> ranges) {
  std::size_t count = 0;
  for (const TokenRange& range : ranges) {
    if (range.first + std::size_t{range.count} > kVocabulary)
      throw std::runtime_error("a token range leaves the vocabulary");
    count += range.count;
  }
  logits_.Reserve(ops_, count);
  std::size_t offset = 0;
  for (const TokenRange& range : ranges) {
    ops_.MatMul(last_.get(), 1, table_.Rows(range.first, range.count),
                logits_.get() + offset, false);
    offset += range.count;
  }
  std::vector<float> logits(count);
  ops_.Download(logits.data(), logits_.get(), count * sizeof(float));
  return logits;
}

}  // namespace gufo::models::ace_music_flash
