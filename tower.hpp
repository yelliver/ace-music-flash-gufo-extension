#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_TOWER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_TOWER_HPP_

#include <cstddef>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "ops.hpp"

namespace gufo::models::ace_music_flash {

/// The Qwen3.5 layer stack that the language model, the two text encoders and
/// the DiT share: three gated delta (linear attention) layers, then one full
/// attention layer.
inline constexpr std::size_t kTowerLayers = 24;
inline constexpr std::size_t kLinearHeads = 16;
inline constexpr std::size_t kLinearDim = 128;
inline constexpr std::size_t kLinearWidth = kLinearHeads * kLinearDim;
inline constexpr std::size_t kConvHistory = 3;
inline constexpr std::size_t kHeads = 8;
inline constexpr std::size_t kKvHeads = 2;
inline constexpr std::size_t kHeadDim = 256;
inline constexpr std::size_t kRotaryDim = 64;
inline constexpr float kRopeBase = 1e7F;
inline constexpr float kNormEpsilon = 1e-6F;

constexpr bool IsLinearLayer(std::size_t layer) { return layer % 4 != 3; }

/// What one layer visit remembers between calls.
class LayerState {
public:
  /// `capacity` is the number of positions full attention can cache.
  LayerState(Ops& ops, bool linear, std::size_t capacity);

  /// Forgets everything; attention entries are overwritten, not cleared.
  void Reset(Ops& ops) const;

private:
  friend class Tower;
  Buffer history_;
  Buffer delta_;
  Buffer keys_;
  Buffer values_;
};

/// The DiT's read of 16 learned rows on its audio positions.
struct Refiner {
  Buffer keys;
  Buffer values;
  float scale{0.0F};
};

struct LayerCall {
  std::size_t rows;
  /// Positions already in the state.
  std::size_t past{0};
  bool causal{true};
  /// Linear attention scans from the last row to the first.
  bool reverse{false};
  /// The first row the refiner applies to.
  std::size_t audio_start{0};
};

class Tower {
public:
  /// Reads `<prefix>layers.N.*`. `refined` loads the refiner of the layers
  /// that have one; `packed` stores the matrices in 12 bits.
  Tower(Ops& ops, const Checkpoint& checkpoint, const std::string& prefix,
        std::size_t hidden, std::size_t intermediate, bool refined,
        bool packed = false);

  /// Runs physical layer `layer` on `hidden` (`[rows][hidden]`) in place.
  void Run(std::size_t layer, float* hidden, LayerState& state,
           const LayerCall& call);

  [[nodiscard]] std::size_t hidden() const { return hidden_; }

private:
  struct Layer {
    Buffer input_gain;
    Buffer output_gain;
    Bf16Matrix gate;
    Bf16Matrix up;
    Bf16Matrix down;
    // Linear attention.
    Bf16Matrix qkv;
    Bf16Matrix z;
    Bf16Matrix beta;
    Bf16Matrix decay;
    Bf16Matrix out;
    Buffer convolution;
    Buffer rate;
    Buffer bias;
    Buffer mixer_gain;
    // Full attention; `out` is shared.
    Bf16Matrix query;
    Bf16Matrix key;
    Bf16Matrix value;
    Buffer query_gain;
    Buffer key_gain;
    Refiner refiner;
  };

  void Linear(const Layer& layer, LayerState& state, const LayerCall& call);
  void Full(const Layer& layer, LayerState& state, const LayerCall& call);
  void Refine(const Layer& layer, const float* query, std::size_t heads,
              std::size_t dim, const LayerCall& call);
  void Reserve(std::size_t rows);

  Ops& ops_;
  std::size_t hidden_;
  std::size_t intermediate_;
  std::vector<Layer> layers_;
  // Work space for one call.
  Buffer normalized_;
  Buffer mixed_;
  Buffer reversed_;
  Buffer wide_a_;
  Buffer wide_b_;
  Buffer heads_a_;
  Buffer heads_b_;
  Buffer beta_;
  Buffer decay_;
  std::size_t rows_{0};
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_TOWER_HPP_
