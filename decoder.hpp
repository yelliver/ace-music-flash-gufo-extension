#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_DECODER_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_DECODER_HPP_

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "ops.hpp"

namespace gufo::models::ace_music_flash {

/// The spectral audio decoder: a latent at 25 Hz to the complex spectra of
/// both channels, then an inverse STFT on the host to 48 kHz audio.
class AudioDecoder {
public:
  static constexpr std::size_t kSampleRate = 48000;
  static constexpr std::size_t kSamplesPerFrame = 1920;
  static constexpr std::size_t kBins = 2048;
  static constexpr std::size_t kSpectraPerFrame = 4;
  using Progress = std::function<bool(std::size_t done, std::size_t total)>;

  /// `root` holds the decoder's weights.safetensors.
  AudioDecoder(Ops& ops, const std::filesystem::path& root);

  /// Decodes `[frames][128]` in overlapping chunks to interleaved stereo.
  /// Returns no samples when `progress` stopped it.
  [[nodiscard]] std::vector<float> Decode(std::span<const float> latent,
                                          const Progress& progress);
  /// The spectra of one chunk: left, then right, each
  /// `[frames * 4][2048][real, imaginary]`.
  [[nodiscard]] std::array<std::vector<float>, 2> Spectra(
      std::span<const float> latent);

private:
  struct Snake {
    Buffer alpha;
    Buffer inverse_beta;
  };
  struct Dense {
    Buffer weight;
    Buffer bias;
  };
  struct Block {
    std::size_t inputs;
    std::size_t outputs;
    ImageShape stride;
    Snake act;
    Dense convolution;
    Dense upsample;
    Dense shortcut;
  };

  Snake LoadSnake(const Checkpoint& checkpoint, const std::string& name,
                  std::size_t width);
  Dense LoadDense(const Checkpoint& checkpoint, const std::string& name,
                  std::initializer_list<std::size_t> shape);
  Block LoadBlock(const Checkpoint& checkpoint, const std::string& name,
                  std::size_t inputs, std::size_t outputs, ImageShape stride,
                  std::size_t bins);
  void Apply(const Dense& dense, const float* x, std::size_t rows,
             std::size_t inputs, std::size_t outputs, float* y);
  /// Runs `block` on `x_`, leaves the result there and returns its shape.
  ImageShape Run(const Block& block, ImageShape shape);

  Ops& ops_;
  Snake bottleneck_in_;
  Snake bottleneck_out_;
  Dense bottleneck_first_;
  Dense bottleneck_second_;
  Dense bottleneck_shortcut_;
  Block split_;
  std::vector<Block> stages_;
  Dense output_;
  Buffer x_;
  Buffer y_;
  Buffer shortcut_;
  Buffer both_;
};

/// The centered inverse STFT of `spectra` (`[count][2048][re, im]`, without
/// the Nyquist bin) with a Hann window of 4096 and hop 480: `samples` values.
[[nodiscard]] std::vector<float> InverseStft(std::span<const float> spectra,
                                             std::size_t samples);

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_DECODER_HPP_
