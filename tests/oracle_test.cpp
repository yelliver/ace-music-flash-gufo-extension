// The three model graphs against the tensors reference/run_official.py
// recorded from the official code, both in FP32.
//
//   ace_music_flash_oracle_test [lm] [dit] [decoder] [official]
//
// With "official" the GPU rounds products as the official program does, which
// is how songs are made; the limits are wider then. Without it everything
// runs in FP32, where a mistake cannot hide in the rounding.
//
// ACE_MUSIC_FLASH_MODEL_DIR is the released snapshot, ACE_MUSIC_FLASH_ORACLE_DIR
// holds the records. Exits 77 (skip) when either is not set.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/safetensors.hpp>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "decoder.hpp"
#include "language_model.hpp"
#include "ops.hpp"
#include "renderer.hpp"
#if defined(ACE_MUSIC_FLASH_TEST_HIP)
#include "hip/hip_ops.hpp"
#else
#include "tests/cpu_ops.hpp"
#endif

namespace flash = gufo::models::ace_music_flash;

namespace {

int failures = 0;
/// The least limit, for results that are rounded on purpose.
double least_limit = 0.0;

class Record {
public:
  explicit Record(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open " + path.string());
    bytes_.assign(std::istreambuf_iterator<char>(input), {});
    header_ = gufo::safetensors::Parse(std::as_bytes(std::span(bytes_)));
  }
  template<typename T>
  std::vector<T> Read(const std::string& name) const {
    for (const auto& tensor : header_.tensors)
      if (tensor.name == name) {
        std::vector<T> values((tensor.end - tensor.begin) / sizeof(T));
        std::memcpy(values.data(),
                    bytes_.data() + header_.payload_offset + tensor.begin,
                    values.size() * sizeof(T));
        return values;
      }
    throw std::runtime_error("the record has no " + name);
  }

private:
  std::vector<char> bytes_;
  gufo::safetensors::Header header_;
};

/// Checks the relative error ||actual - expected|| / ||expected||.
void Compare(const char* label, std::span<const float> actual,
             std::span<const float> expected, double limit) {
  limit = std::max(limit, least_limit);
  double difference = 0.0;
  double norm = 0.0;
  const std::size_t count = std::min(actual.size(), expected.size());
  for (std::size_t i = 0; i < count; ++i) {
    const double error = static_cast<double>(actual[i]) - expected[i];
    difference += error * error;
    norm += static_cast<double>(expected[i]) * expected[i];
  }
  const double relative = std::sqrt(difference / norm);
  const bool ok = actual.size() == expected.size() && relative <= limit;
  std::printf("%s %-28s relative error %.3g (limit %.0e)\n",
              ok ? "ok  " : "FAIL", label, relative, limit);
  std::fflush(stdout);
  failures += ok ? 0 : 1;
}

void TestLanguageModel(flash::Ops& ops, const std::filesystem::path& model,
                       const std::filesystem::path& oracle) {
  const Record record(oracle / "lm.safetensors");
  const auto ids = record.Read<std::int32_t>("ids");
  const auto split =
      static_cast<std::size_t>(record.Read<std::int32_t>("split").front());
  const auto expected = record.Read<float>("logits");
  constexpr std::size_t kVocabulary = flash::LanguageModel::kVocabulary;
  Compare("initial loop state",
          flash::InitialLoopState(4, flash::LanguageModel::kHidden),
          record.Read<float>("initial_state"), 1e-5);

  flash::LanguageModel lm(ops, model / "lm", 2, 1024);
  const flash::TokenRange all[] = {{0, kVocabulary}};
  const auto row = [&](std::size_t index) {
    return std::span(expected).subspan(index * kVocabulary, kVocabulary);
  };
  lm.Reset();
  lm.Append(std::span(ids).first(split));
  Compare("prefill logits", lm.Score(all), row(0), 1e-3);
  for (std::size_t i = split; i < ids.size(); ++i) {
    lm.Append(std::span(ids).subspan(i, 1));
    const auto logits = lm.Score(all);
    const auto want = row(i - split + 1);
    Compare("step logits", logits, want, 1e-3);
    if (std::ranges::max_element(logits) - logits.begin() !=
        std::ranges::max_element(want) - want.begin()) {
      std::printf("FAIL step %zu picks another token\n", i);
      ++failures;
    }
  }
  // Two pieces of prompt must leave the same state as one.
  lm.Reset();
  lm.Append(std::span(ids).first(split / 2));
  lm.Append(std::span(ids).subspan(split / 2, split - split / 2));
  const flash::TokenRange part[] = {{100, 50}, {kVocabulary - 10, 10}};
  std::vector<float> want(row(0).begin() + 100, row(0).begin() + 150);
  want.insert(want.end(), row(0).end() - 10, row(0).end());
  Compare("split prefill, two ranges", lm.Score(part), want, 1e-3);
}

void TestRenderer(flash::Ops& ops, const std::filesystem::path& model,
                  const std::filesystem::path& oracle) {
  const Record record(oracle / "dit.safetensors");
  flash::Renderer renderer(ops, model / "dit");
  renderer.Prepare(record.Read<std::int32_t>("prompt_ids"),
                   record.Read<std::int32_t>("lyric_ids"),
                   record.Read<std::int32_t>("music_tokens"));
  Compare("prompt encoder", renderer.PromptCondition(),
          record.Read<float>("prompt"), 1e-3);
  Compare("lyric encoder", renderer.LyricCondition(),
          record.Read<float>("lyric"), 1e-3);
  const auto noise = record.Read<float>("noise");
  auto velocity = record.Read<float>("velocity");
  velocity.resize(noise.size());  // without the padding row
  Compare("velocity at 0.75", renderer.Velocity(noise, 0.75F), velocity, 1e-3);
  Compare("latent",
          renderer.Solve(noise, record.Read<std::int32_t>("steps").front(), {}),
          record.Read<float>("latent"), 2e-3);
}

void TestDecoder(flash::Ops& ops, const std::filesystem::path& model,
                 const std::filesystem::path& oracle) {
  const Record record(oracle / "decoder.safetensors");
  flash::AudioDecoder decoder(ops, model / "decoder");
  const auto latent = record.Read<float>("latent");
  const auto shorter = std::span(latent).first(
      record.Read<float>("pcm_short").size() /
      (2 * flash::AudioDecoder::kSamplesPerFrame) * flash::kLatentDim);
  const auto spectra = decoder.Spectra(shorter);
  const char* names[] = {"left", "right"};
  for (std::size_t side = 0; side < 2; ++side) {
    // The record is [real, imaginary][time][bin].
    const auto planes = record.Read<float>(names[side]);
    const std::size_t count = planes.size() / 2;
    std::vector<float> expected(planes.size());
    for (std::size_t i = 0; i < count; ++i) {
      expected[2 * i] = planes[i];
      expected[2 * i + 1] = planes[count + i];
    }
    Compare(names[side], spectra[side], expected, 1e-4);
  }
  Compare("short audio", decoder.Decode(shorter, {}),
          record.Read<float>("pcm_short"), 1e-4);
  Compare("audio over chunk seams", decoder.Decode(latent, {}),
          record.Read<float>("pcm"), 1e-4);
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = std::getenv("ACE_MUSIC_FLASH_MODEL_DIR");
  const char* oracle = std::getenv("ACE_MUSIC_FLASH_ORACLE_DIR");
  if (model == nullptr || oracle == nullptr) {
    std::puts("skip: set ACE_MUSIC_FLASH_MODEL_DIR and "
              "ACE_MUSIC_FLASH_ORACLE_DIR");
    return 77;
  }
  const std::vector<std::string> stages(argv + 1, argv + argc);
  const auto wanted = [&](const char* name) {
    return stages.empty() || std::ranges::find(stages, name) != stages.end();
  };
  try {
#if defined(ACE_MUSIC_FLASH_TEST_HIP)
    const bool official = std::ranges::find(stages, "official") != stages.end();
    least_limit = official ? 5e-2 : 0.0;
    const auto ops = flash::hip::MakeHipOps(
        official ? flash::hip::Numerics::kOfficial
                 : flash::hip::Numerics::kF32);
#else
    const auto ops = flash::MakeCpuOps();
#endif
    if (wanted("decoder"))
      TestDecoder(*ops, model, oracle);
    if (wanted("lm"))
      TestLanguageModel(*ops, model, oracle);
    if (wanted("dit"))
      TestRenderer(*ops, model, oracle);
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
  return failures == 0 ? 0 : 1;
}
