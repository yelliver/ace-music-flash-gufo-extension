#include "decoder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <utility>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::size_t kLatent = 128;
constexpr std::size_t kWide = 8192;
constexpr std::size_t kFirstBins = 8;
constexpr std::size_t kFirstChannels = 1024;
constexpr std::size_t kLastChannels = 128;
constexpr std::size_t kOutputKernel = 7;
constexpr std::size_t kChunk = 128;
constexpr std::size_t kOverlap = 32;
constexpr std::size_t kFft = 4096;
constexpr std::size_t kHop = 480;

/// In-place radix-2 transform of `kFft` values with positive exponents and no
/// scaling.
void InverseFft(std::vector<std::complex<double>>& x,
                const std::vector<std::complex<double>>& roots) {
  const std::size_t size = x.size();
  for (std::size_t i = 1, j = 0; i < size; ++i) {
    std::size_t bit = size >> 1U;
    for (; (j & bit) != 0; bit >>= 1U)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(x[i], x[j]);
  }
  for (std::size_t length = 2; length <= size; length *= 2) {
    const std::size_t half = length / 2;
    const std::size_t stride = size / length;
    for (std::size_t start = 0; start < size; start += length)
      for (std::size_t i = 0; i < half; ++i) {
        // Written out: the library's product also handles infinities.
        const std::complex<double> value = x[start + half + i];
        const std::complex<double> root = roots[i * stride];
        const std::complex<double> odd{
            value.real() * root.real() - value.imag() * root.imag(),
            value.real() * root.imag() + value.imag() * root.real()};
        x[start + half + i] = x[start + i] - odd;
        x[start + i] += odd;
      }
  }
}

}  // namespace

std::vector<float> InverseStft(std::span<const float> spectra,
                               std::size_t samples) {
  constexpr std::size_t kBins = AudioDecoder::kBins;
  const std::size_t count = spectra.size() / (2 * kBins);
  const std::size_t total = kFft + (count - 1) * kHop;
  if (count == 0 || samples + kFft / 2 > total)
    throw std::runtime_error("the spectrum is too short for its audio");
  std::vector<double> window(kFft);
  std::vector<std::complex<double>> roots(kFft / 2);
  for (std::size_t i = 0; i < kFft; ++i) {
    const double angle = 2.0 * std::numbers::pi * static_cast<double>(i) / kFft;
    window[i] = 0.5 - 0.5 * std::cos(angle);
    if (i < roots.size())
      roots[i] = std::polar(1.0, angle);
  }
  // The transforms run on several threads; the overlapping frames are added
  // in order afterwards, so the result does not depend on the thread count.
  std::vector<double> waves(count * kFft);
  const auto transform = [&](std::size_t first, std::size_t last) {
    std::vector<std::complex<double>> frame(kFft);
    for (std::size_t f = first; f < last; ++f) {
      const float* bins = spectra.data() + f * 2 * kBins;
      // A real signal's zero and Nyquist bins are real.
      frame[0] = bins[0];
      frame[kFft / 2] = 0.0;
      for (std::size_t b = 1; b < kBins; ++b) {
        frame[b] = {bins[2 * b], bins[2 * b + 1]};
        frame[kFft - b] = std::conj(frame[b]);
      }
      InverseFft(frame, roots);
      for (std::size_t i = 0; i < kFft; ++i)
        waves[f * kFft + i] = frame[i].real() / kFft * window[i];
    }
  };
  const std::size_t workers = std::clamp<std::size_t>(
      std::thread::hardware_concurrency(), 1, std::min<std::size_t>(count, 16));
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < workers; ++t)
    threads.emplace_back(transform, count * t / workers,
                         count * (t + 1) / workers);
  for (std::thread& thread : threads)
    thread.join();
  std::vector<double> sum(total, 0.0);
  std::vector<double> weight(total, 0.0);
  for (std::size_t f = 0; f < count; ++f)
    for (std::size_t i = 0; i < kFft; ++i) {
      sum[f * kHop + i] += waves[f * kFft + i];
      weight[f * kHop + i] += window[i] * window[i];
    }
  std::vector<float> audio(samples);
  for (std::size_t i = 0; i < samples; ++i)
    audio[i] =
        static_cast<float>(sum[kFft / 2 + i] / weight[kFft / 2 + i]);
  return audio;
}

AudioDecoder::Snake AudioDecoder::LoadSnake(const Checkpoint& checkpoint,
                                            const std::string& name,
                                            std::size_t width) {
  return {Buffer(ops_, checkpoint.Floats(name + ".alpha", {width})),
          Buffer(ops_, checkpoint.Floats(name + ".inverse_beta", {width}))};
}

AudioDecoder::Dense AudioDecoder::LoadDense(
    const Checkpoint& checkpoint, const std::string& name,
    std::initializer_list<std::size_t> shape) {
  return {Buffer(ops_, checkpoint.Floats(name + ".weight", shape)),
          Buffer(ops_, checkpoint.Floats(name + ".bias", {*shape.begin()}))};
}

AudioDecoder::Block AudioDecoder::LoadBlock(
    const Checkpoint& checkpoint, const std::string& name, std::size_t inputs,
    std::size_t outputs, ImageShape stride, std::size_t bins) {
  return {
      inputs,
      outputs,
      stride,
      LoadSnake(checkpoint, name + ".act", bins),
      LoadDense(checkpoint, name + ".conv1", {outputs, 3, 3, inputs}),
      LoadDense(checkpoint, name + ".transposed_conv",
                {outputs, TransposedKernel(stride.time),
                 TransposedKernel(stride.frequency), outputs}),
      LoadDense(checkpoint, name + ".projection", {outputs, inputs}),
  };
}

AudioDecoder::AudioDecoder(Ops& ops, const std::filesystem::path& root)
    : ops_(ops) {
  const Checkpoint checkpoint(root / "weights.safetensors");
  const std::string bottleneck = "bottleneck_block.";
  bottleneck_in_ = LoadSnake(checkpoint, bottleneck + "act", kLatent);
  bottleneck_out_ = LoadSnake(checkpoint, bottleneck + "act2", kWide);
  bottleneck_first_ =
      LoadDense(checkpoint, bottleneck + "conv1", {kWide, kLatent});
  bottleneck_second_ =
      LoadDense(checkpoint, bottleneck + "conv2", {kWide, kWide});
  bottleneck_shortcut_ =
      LoadDense(checkpoint, bottleneck + "shortcut", {kWide, kLatent});
  split_ = LoadBlock(checkpoint, "pre_split_block", kFirstChannels,
                     2 * kFirstChannels, {1, 1}, kFirstBins);
  struct Stage {
    std::size_t outputs;
    ImageShape stride;
  };
  constexpr Stage kStages[] = {{1024, {2, 2}}, {512, {2, 2}}, {512, {1, 2}},
                               {512, {1, 2}},  {256, {1, 4}}, {256, {1, 2}},
                               {128, {1, 2}}};
  std::size_t channels = kFirstChannels;
  std::size_t bins = kFirstBins;
  for (const Stage& stage : kStages) {
    stages_.push_back(LoadBlock(
        checkpoint, "decoder_stream." + std::to_string(stages_.size()),
        channels, stage.outputs, stage.stride, bins));
    channels = stage.outputs;
    bins *= stage.stride.frequency;
  }
  output_ = LoadDense(checkpoint, "output_conv",
                      {2, kOutputKernel, kOutputKernel, kLastChannels});
}

void AudioDecoder::Apply(const Dense& dense, const float* x, std::size_t rows,
                         std::size_t inputs, std::size_t outputs, float* y) {
  ops_.MatMul(x, rows, {dense.weight.get(), outputs, inputs, Storage::kF32}, y,
              false);
  ops_.AddBias(y, rows, outputs, dense.bias.get());
}

ImageShape AudioDecoder::Run(const Block& block, ImageShape shape) {
  const std::size_t pixels = shape.time * shape.frequency;
  const ImageShape larger{shape.time * block.stride.time,
                          shape.frequency * block.stride.frequency};
  const std::size_t outputs = larger.time * larger.frequency * block.outputs;
  shortcut_.Reserve(ops_, pixels * block.outputs);
  y_.Reserve(ops_, std::max(outputs, pixels * block.outputs));
  Apply(block.shortcut, x_.get(), pixels, block.inputs, block.outputs,
        shortcut_.get());
  const auto snake = [&](float* x, std::size_t channels) {
    ops_.Snake(x, block.act.alpha.get(), block.act.inverse_beta.get(), shape,
               channels, false);
  };
  snake(x_.get(), block.inputs);
  ops_.Conv2d(x_.get(), shape, block.inputs, block.convolution.weight.get(),
              block.convolution.bias.get(), 3, block.outputs, y_.get());
  snake(y_.get(), block.outputs);
  x_.Reserve(ops_, outputs);
  ops_.ConvTranspose2d(y_.get(), shape, block.outputs,
                       block.upsample.weight.get(), block.upsample.bias.get(),
                       block.stride, block.outputs, x_.get());
  ops_.AddUpsampled(shortcut_.get(), shape, block.outputs, block.stride,
                    x_.get());
  return larger;
}

std::array<std::vector<float>, 2> AudioDecoder::Spectra(
    std::span<const float> latent) {
  const std::size_t frames = latent.size() / kLatent;
  Buffer input(ops_, latent);
  x_.Reserve(ops_, frames * kWide);
  y_.Reserve(ops_, frames * kWide);
  shortcut_.Reserve(ops_, frames * kWide);
  Apply(bottleneck_shortcut_, input.get(), frames, kLatent, kWide,
        shortcut_.get());
  const ImageShape line{frames, 1};
  ops_.Snake(input.get(), bottleneck_in_.alpha.get(),
             bottleneck_in_.inverse_beta.get(), line, kLatent, true);
  Apply(bottleneck_first_, input.get(), frames, kLatent, kWide, x_.get());
  ops_.Snake(x_.get(), bottleneck_out_.alpha.get(),
             bottleneck_out_.inverse_beta.get(), line, kWide, true);
  Apply(bottleneck_second_, x_.get(), frames, kWide, kWide, y_.get());
  ops_.Add(y_.get(), shortcut_.get(), 1.0F, frames * kWide);
  // Every group of eight channels becomes the eight first frequency bins.
  ops_.Transpose(y_.get(), x_.get(), frames, kFirstChannels, kFirstBins);
  const ImageShape first = Run(split_, {frames, kFirstBins});
  const std::size_t pixels = first.time * first.frequency;
  both_.Reserve(ops_, pixels * 2 * kFirstChannels);
  ops_.Copy(both_.get(), x_.get(), pixels * 2 * kFirstChannels);

  std::array<std::vector<float>, 2> spectra;
  for (std::size_t side = 0; side < spectra.size(); ++side) {
    ops_.CopyColumns(both_.get() + side * kFirstChannels, 2 * kFirstChannels,
                     x_.get(), kFirstChannels, pixels, kFirstChannels);
    ImageShape shape = first;
    for (const Block& stage : stages_)
      shape = Run(stage, shape);
    y_.Reserve(ops_, shape.time * shape.frequency * 2);
    ops_.Conv2d(x_.get(), shape, kLastChannels, output_.weight.get(),
                output_.bias.get(), kOutputKernel, 2, y_.get());
    spectra[side].resize(shape.time * shape.frequency * 2);
    ops_.Download(spectra[side].data(), y_.get(),
                  spectra[side].size() * sizeof(float));
  }
  return spectra;
}

std::vector<float> AudioDecoder::Decode(std::span<const float> latent,
                                        const Progress& progress) {
  const std::size_t frames = latent.size() / kLatent;
  if (frames == 0 || latent.size() % kLatent != 0)
    throw std::runtime_error("bad latent size");
  const std::size_t last = frames > kChunk ? frames - kChunk : 0;
  std::vector<std::size_t> starts;
  for (std::size_t start = 0; start < last; start += kChunk - kOverlap)
    starts.push_back(start);
  starts.push_back(last);

  std::vector<float> audio(frames * kSamplesPerFrame * 2);
  std::size_t position = 0;
  for (std::size_t index = 0; index < starts.size(); ++index) {
    if (progress && !progress(index, starts.size()))
      return {};
    const std::size_t start = starts[index];
    const std::size_t end = std::min(frames, start + kChunk);
    const std::size_t stable = start == last ? end : end - kOverlap / 2;
    if (stable <= position)
      continue;
    const auto spectra =
        Spectra(latent.subspan(start * kLatent, (end - start) * kLatent));
    for (std::size_t side = 0; side < 2; ++side) {
      const std::vector<float> wave =
          InverseStft(spectra[side], (end - start) * kSamplesPerFrame);
      for (std::size_t i = position * kSamplesPerFrame;
           i < stable * kSamplesPerFrame; ++i)
        audio[2 * i + side] = wave[i - start * kSamplesPerFrame];
    }
    position = stable;
  }
  return audio;
}

}  // namespace gufo::models::ace_music_flash
