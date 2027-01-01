#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_RENDERER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_RENDERER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

#include "checkpoint.hpp"
#include "ops.hpp"
#include "tower.hpp"

namespace gufo::models::ace_music_flash {

inline constexpr std::size_t kLatentDim = 128;

/// Turns music tokens and the two text conditions into the audio latent: two
/// causal text encoders and a flow-matching DiT, solved with the explicit
/// midpoint method over a whole song at once.
class Renderer {
public:
  /// Stops the solve when it returns false.
  using Progress = std::function<bool(std::size_t done, std::size_t total)>;

  /// `root` holds the DiT's weights.safetensors.
  Renderer(Ops& ops, const std::filesystem::path& root);

  /// Encodes the texts and prepares a song of `tokens.size()` frames.
  void Prepare(std::span<const std::int32_t> prompt_ids,
               std::span<const std::int32_t> lyric_ids,
               std::span<const std::int32_t> tokens);
  /// The velocity `[frames][128]` at time `time` for `state`, same shape.
  [[nodiscard]] std::vector<float> Velocity(std::span<const float> state,
                                            float time);
  /// Solves from `noise` (`[frames][128]`) with `steps` midpoint steps, two
  /// model calls each. Returns an empty latent when `progress` stopped it.
  [[nodiscard]] std::vector<float> Solve(std::span<const float> noise,
                                         int steps, const Progress& progress);

  /// The encoder outputs of the last `Prepare`, `[rows][1024]`.
  [[nodiscard]] std::vector<float> PromptCondition() const;
  [[nodiscard]] std::vector<float> LyricCondition() const;

private:
  struct Encoder {
    Encoder(Ops& ops, const Checkpoint& checkpoint, const std::string& prefix);
    Bf16Matrix table;
    Tower tower;
    Buffer gain;
  };
  struct Projection {
    Bf16Matrix weight;
    Buffer bias;
  };

  Projection LoadProjection(const std::string& name, std::size_t outputs,
                            std::size_t inputs);
  void Project(const Projection& projection, const float* x, std::size_t rows,
               float* y);
  void Encode(Encoder& encoder, std::span<const std::int32_t> ids,
              Buffer& output);
  std::vector<float> Host(const Buffer& buffer, std::size_t count) const;
  /// Evaluates the model on `value_` into `velocity_`.
  void Evaluate(float time);

  Ops& ops_;
  Checkpoint checkpoint_;
  Encoder prompt_encoder_;
  Encoder lyric_encoder_;
  Tower tower_;
  Projection prompt_projection_;
  Projection lyric_projection_;
  Projection source_projection_;
  Projection target_projection_;
  Projection input_projection_;
  Projection time_first_;
  Projection time_second_;
  Bf16Matrix mask_table_;
  Bf16Matrix mark_table_;
  Bf16Matrix token_table_;
  Bf16Matrix token_projection_;
  Buffer voice_;
  Buffer final_gain_;
  /// The output convolution and the flow head, folded into one projection.
  Buffer head_;
  Buffer head_bias_;
  std::vector<float> silence_;
  std::vector<LayerState> states_;
  std::size_t capacity_{0};

  // The prepared song.
  std::size_t prompt_rows_{0};
  std::size_t lyric_rows_{0};
  std::size_t frames_{0};
  /// Frames rounded up to an even count with silence.
  std::size_t padded_{0};
  Buffer prompt_;
  Buffer lyric_;
  Buffer prefix_;
  Buffer tokens_;
  Buffer value_;
  /// `[padded][4 * hidden]`: the latent's projection, then the parts that do
  /// not change during the solve.
  Buffer mixed_;
  Buffer target_;
  Buffer packed_;
  Buffer velocity_;
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_RENDERER_HPP_
