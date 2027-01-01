#include "tower.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::size_t kRefinerRows = 16;
constexpr std::size_t kQkvWidth = 3 * kLinearWidth;
constexpr std::size_t kAttentionWidth = kHeads * kHeadDim;
constexpr std::size_t kKvWidth = kKvHeads * kHeadDim;
constexpr std::size_t kConvKernel = kConvHistory + 1;

/// Qwen3.5 stores the gain of its RMS norms minus one.
Buffer CenteredGain(Ops& ops, const Checkpoint& checkpoint,
                    const std::string& name, std::size_t width) {
  std::vector<float> gain = checkpoint.Floats(name, {width});
  for (float& value : gain)
    value += 1.0F;
  return Buffer(ops, gain);
}

}  // namespace

LayerState::LayerState(Ops& ops, bool linear, std::size_t capacity) {
  if (linear) {
    history_ = Buffer(ops, kConvHistory * kQkvWidth);
    delta_ = Buffer(ops, kLinearHeads * kLinearDim * kLinearDim);
  } else {
    keys_ = Buffer(ops, capacity * kKvWidth);
    values_ = Buffer(ops, capacity * kKvWidth);
  }
}

void LayerState::Reset(Ops& ops) const {
  if (history_.size() == 0)
    return;
  ops.Zero(history_.get(), history_.size());
  ops.Zero(delta_.get(), delta_.size());
}

Tower::Tower(Ops& ops, const Checkpoint& checkpoint, const std::string& prefix,
             std::size_t hidden, std::size_t intermediate, bool refined,
             bool packed)
    : ops_(ops), hidden_(hidden), intermediate_(intermediate) {
  layers_.reserve(kTowerLayers);
  for (std::size_t index = 0; index < kTowerLayers; ++index) {
    const std::string base = prefix + "layers." + std::to_string(index) + ".";
    const auto matrix = [&](const char* name, std::size_t outputs,
                            std::size_t inputs) {
      return Bf16Matrix(ops, checkpoint, base + name + ".weight", outputs,
                        inputs, packed);
    };
    Layer layer;
    layer.input_gain = CenteredGain(ops, checkpoint,
                                    base + "input_layernorm.weight", hidden);
    layer.output_gain = CenteredGain(
        ops, checkpoint, base + "post_attention_layernorm.weight", hidden);
    layer.gate = matrix("mlp.gate_proj", intermediate, hidden);
    layer.up = matrix("mlp.up_proj", intermediate, hidden);
    layer.down = matrix("mlp.down_proj", hidden, intermediate);
    if (IsLinearLayer(index)) {
      const std::string mixer = base + "linear_attn.";
      layer.qkv = matrix("linear_attn.in_proj_qkv", kQkvWidth, hidden);
      layer.z = matrix("linear_attn.in_proj_z", kLinearWidth, hidden);
      layer.beta = matrix("linear_attn.in_proj_b", kLinearHeads, hidden);
      layer.decay = matrix("linear_attn.in_proj_a", kLinearHeads, hidden);
      layer.out = matrix("linear_attn.out_proj", hidden, kLinearWidth);
      layer.convolution =
          Buffer(ops, checkpoint.Floats(mixer + "conv1d.weight",
                                        {kQkvWidth, 1, kConvKernel}));
      std::vector<float> rate =
          checkpoint.Floats(mixer + "A_log", {kLinearHeads});
      for (float& value : rate)
        value = std::exp(value);
      layer.rate = Buffer(ops, rate);
      layer.bias =
          Buffer(ops, checkpoint.Floats(mixer + "dt_bias", {kLinearHeads}));
      // The one norm whose gain is stored as it is.
      layer.mixer_gain =
          Buffer(ops, checkpoint.Floats(mixer + "norm.weight", {kLinearDim}));
    } else {
      layer.query = matrix("self_attn.q_proj", 2 * kAttentionWidth, hidden);
      layer.key = matrix("self_attn.k_proj", kKvWidth, hidden);
      layer.value = matrix("self_attn.v_proj", kKvWidth, hidden);
      layer.out = matrix("self_attn.o_proj", hidden, kAttentionWidth);
      layer.query_gain = CenteredGain(
          ops, checkpoint, base + "self_attn.q_norm.weight", kHeadDim);
      layer.key_gain = CenteredGain(
          ops, checkpoint, base + "self_attn.k_norm.weight", kHeadDim);
    }
    if (refined && checkpoint.Contains(base + "refiner_key")) {
      layer.refiner.keys = Buffer(
          ops, checkpoint.Floats(base + "refiner_key", {kRefinerRows, 2048}));
      layer.refiner.values = Buffer(
          ops, checkpoint.Floats(base + "refiner_value", {kRefinerRows, 2048}));
      layer.refiner.scale =
          checkpoint.Floats(base + "refiner_scale", {}).front();
    }
    layers_.push_back(std::move(layer));
  }
}

void Tower::Reserve(std::size_t rows) {
  if (rows <= rows_)
    return;
  // An allocation may throw after another buffer has been freed.
  rows_ = 0;
  normalized_.Reserve(ops_, rows * hidden_);
  mixed_.Reserve(ops_, rows * hidden_);
  reversed_.Reserve(ops_, rows * std::max(hidden_, kLinearWidth));
  const std::size_t wide = std::max(kQkvWidth, intermediate_);
  wide_a_.Reserve(ops_, rows * wide);
  wide_b_.Reserve(ops_, rows * wide);
  heads_a_.Reserve(ops_, rows * kLinearWidth);
  heads_b_.Reserve(ops_, rows * kLinearWidth);
  beta_.Reserve(ops_, rows * kLinearHeads);
  decay_.Reserve(ops_, rows * kLinearHeads);
  rows_ = rows;
}

void Tower::Run(std::size_t index, float* hidden, LayerState& state,
                const LayerCall& call) {
  const Layer& layer = layers_.at(index);
  const std::size_t rows = call.rows;
  Reserve(rows);
  ops_.RmsNorm(hidden, layer.input_gain.get(), normalized_.get(), rows, hidden_,
               kNormEpsilon);
  if (IsLinearLayer(index))
    Linear(layer, state, call);
  else
    Full(layer, state, call);
  ops_.AddRmsNorm(hidden, mixed_.get(), layer.output_gain.get(),
                  normalized_.get(), rows, hidden_, kNormEpsilon);
  const Product gates[] = {{layer.gate.get(), wide_a_.get()},
                           {layer.up.get(), wide_b_.get()}};
  ops_.MatMulEach(normalized_.get(), rows, gates);
  ops_.MulSilu(wide_b_.get(), wide_a_.get(), rows * intermediate_);
  ops_.MatMul(wide_b_.get(), rows, layer.down.get(), hidden, true);
}

void Tower::Linear(const Layer& layer, LayerState& state,
                   const LayerCall& call) {
  const std::size_t rows = call.rows;
  const float* input = normalized_.get();
  if (call.reverse) {
    ops_.ReverseRows(input, reversed_.get(), rows, hidden_);
    input = reversed_.get();
  }
  float* const output = heads_a_.get();
  float* const z = heads_b_.get();
  const Product inputs[] = {{layer.qkv.get(), wide_a_.get()},
                            {layer.z.get(), z},
                            {layer.beta.get(), beta_.get()},
                            {layer.decay.get(), decay_.get()}};
  ops_.MatMulEach(input, rows, inputs);
  ops_.CausalConvSilu(wide_a_.get(), layer.convolution.get(),
                      state.history_.get(), wide_b_.get(), rows, kQkvWidth);
  ops_.DeltaRule(wide_b_.get(), beta_.get(), decay_.get(), layer.rate.get(),
                 layer.bias.get(), state.delta_.get(), output,
                 {rows, kLinearHeads, kLinearDim});
  ops_.RmsNormSilu(output, layer.mixer_gain.get(), z, rows * kLinearHeads,
                   kLinearDim, kNormEpsilon);
  if (!call.reverse) {
    ops_.MatMul(output, rows, layer.out.get(), mixed_.get(), false);
  } else {
    ops_.MatMul(output, rows, layer.out.get(), reversed_.get(), false);
    ops_.ReverseRows(reversed_.get(), mixed_.get(), rows, hidden_);
  }
  if (layer.refiner.keys.size() == 0)
    return;
  // The refiner reads with the query channels after the convolution.
  float* query = heads_a_.get();
  ops_.CopyColumns(wide_b_.get(), kQkvWidth, query, kLinearWidth, rows,
                   kLinearWidth);
  if (call.reverse) {
    ops_.ReverseRows(query, heads_b_.get(), rows, kLinearWidth);
    query = heads_b_.get();
  }
  Refine(layer, query, kLinearHeads, kLinearDim, call);
}

void Tower::Full(const Layer& layer, LayerState& state, const LayerCall& call) {
  const std::size_t rows = call.rows;
  const float* input = normalized_.get();
  float* const query = heads_a_.get();
  float* const attended = heads_b_.get();
  if ((call.past + rows) * kKvWidth > state.keys_.size())
    throw std::runtime_error("the attention cache is full");
  float* const keys = state.keys_.get() + call.past * kKvWidth;
  float* const values = state.values_.get() + call.past * kKvWidth;

  // Every head's projection holds its query, then its output gate.
  const Product inputs[] = {{layer.query.get(), wide_a_.get()},
                            {layer.key.get(), keys},
                            {layer.value.get(), values}};
  ops_.MatMulEach(input, rows, inputs);
  ops_.RmsNormRope(wide_a_.get(), 2 * kHeadDim, layer.query_gain.get(), query,
                   {rows, kHeads, kHeadDim, kRotaryDim, call.past, kRopeBase},
                   kNormEpsilon);
  ops_.RmsNormRope(keys, kHeadDim, layer.key_gain.get(), keys,
                   {rows, kKvHeads, kHeadDim, kRotaryDim, call.past, kRopeBase},
                   kNormEpsilon);
  ops_.Attention(query, state.keys_.get(), state.values_.get(), attended,
                 {rows, call.past + rows, kHeads, kKvHeads, kHeadDim,
                  call.causal});
  ops_.MulSigmoid(attended, wide_a_.get() + kHeadDim, 2 * kHeadDim,
                  rows * kHeads, kHeadDim);
  ops_.MatMul(attended, rows, layer.out.get(), mixed_.get(), false);
  if (layer.refiner.keys.size() != 0)
    Refine(layer, query, kHeads, kHeadDim, call);
}

void Tower::Refine(const Layer& layer, const float* query, std::size_t heads,
                   std::size_t dim, const LayerCall& call) {
  const std::size_t width = heads * dim;
  const std::size_t rows = call.rows - call.audio_start;
  ops_.Attention(query + call.audio_start * width, layer.refiner.keys.get(),
                 layer.refiner.values.get(), wide_a_.get(),
                 {rows, kRefinerRows, heads, heads, dim, false});
  ops_.Add(mixed_.get() + call.audio_start * hidden_, wide_a_.get(),
           layer.refiner.scale, rows * width);
}

}  // namespace gufo::models::ace_music_flash
