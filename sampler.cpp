#include "sampler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace gufo::models::ace_music_flash {
namespace {

/// The inverse error function: Giles' approximation, then two Newton steps.
double InverseErf(double x) {
  double w = -std::log((1.0 - x) * (1.0 + x));
  double p = 0.0;
  if (w < 5.0) {
    w -= 2.5;
    for (const double c :
         {2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06,
          0.00021858087, -0.00125372503, -0.00417768164, 0.246640727,
          1.50140941})
      p = c + p * w;
  } else {
    w = std::sqrt(w) - 3.0;
    for (const double c :
         {-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844,
          0.00573950773, -0.0076224613, 0.00943887047, 1.00167406, 2.83297682})
      p = c + p * w;
  }
  double y = p * x;
  for (int i = 0; i < 2; ++i)
    y -= (std::erf(y) - x) /
         (2.0 * std::numbers::inv_sqrtpi * std::exp(-y * y));
  return y;
}

}  // namespace

std::vector<Candidate> Candidates(std::vector<float> logits,
                                  std::span<const TokenRange> ranges,
                                  std::span<const std::uint32_t> history,
                                  const Sampling& sampling) {
  const auto index_of = [&](std::uint32_t token) {
    std::size_t offset = 0;
    for (const TokenRange& range : ranges) {
      if (token >= range.first && token - range.first < range.count)
        return offset + (token - range.first);
      offset += range.count;
    }
    return logits.size();
  };
  if (sampling.penalty != 1.0F) {
    std::map<std::uint32_t, int> counts;
    for (const std::uint32_t token : history.last(
             std::min(history.size(), sampling.window)))
      ++counts[token];
    for (const auto& [token, count] : counts) {
      const std::size_t index = index_of(token);
      if (index == logits.size())
        continue;
      const auto factor = static_cast<float>(
          std::pow(static_cast<double>(sampling.penalty), count));
      float& logit = logits[index];
      logit = logit < 0.0F ? logit * factor : logit / factor;
    }
  }
  if (logits.empty() || !std::ranges::all_of(logits, [](float value) {
        return std::isfinite(value);
      }))
    throw std::runtime_error("the language model returned invalid logits");

  const double top = *std::ranges::max_element(logits);
  double total = 0.0;
  std::vector<double> weights(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i)
    total += weights[i] =
        std::exp((static_cast<double>(logits[i]) - top) / sampling.temperature);
  std::vector<std::uint32_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0U);
  const std::size_t limit =
      std::min(std::max<std::size_t>(sampling.top_k, 1), order.size());
  std::partial_sort(order.begin(),
                    order.begin() + static_cast<std::ptrdiff_t>(limit),
                    order.end(), [&](std::uint32_t a, std::uint32_t b) {
                      return logits[a] != logits[b] ? logits[a] > logits[b]
                                                    : a < b;
                    });
  // Upstream compares the mass before a token, within the whole distribution,
  // with the threshold; the token that crosses it stays.
  double before = 0.0;
  std::vector<Candidate> kept;
  for (std::size_t i = 0; i < limit; ++i) {
    if (i != 0 && before >= sampling.top_p * total)
      break;
    std::uint32_t token = order[i];
    for (const TokenRange& range : ranges) {
      if (token < range.count) {
        token += range.first;
        break;
      }
      token -= range.count;
    }
    kept.push_back({token, static_cast<float>(weights[order[i]])});
    before += weights[order[i]];
  }
  for (Candidate& candidate : kept)
    candidate.probability =
        static_cast<float>(candidate.probability / before);
  return kept;
}

std::uint32_t Draw(std::span<const Candidate> candidates,
                   std::mt19937_64& generator) {
  double point = static_cast<double>(generator() >> 11U) * 0x1p-53;
  for (const Candidate& candidate : candidates) {
    point -= candidate.probability;
    if (point < 0.0)
      return candidate.token;
  }
  return candidates.back().token;
}

std::vector<float> SeededNoise(std::size_t frames, std::uint64_t seed) {
  const std::size_t half = frames * 128 / 2;
  const auto high = static_cast<std::uint32_t>(seed >> 32U);
  const auto low = static_cast<std::uint32_t>(seed);
  const std::uint32_t keys[] = {high, low, high ^ low ^ 0x1BD11BDAU};
  constexpr int kRotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
  constexpr float kUpper = 0x1.fffffep-1F;
  const auto normal = [&](std::uint32_t bits) {
    float uniform = std::min(static_cast<float>(bits) * 0x1p-32F, kUpper);
    uniform = uniform * 2.0F - kUpper;
    return static_cast<float>(InverseErf(uniform) * std::numbers::sqrt2);
  };
  std::vector<float> noise(2 * half);
  for (std::size_t i = 0; i < half; ++i) {
    std::uint32_t left = static_cast<std::uint32_t>(i) + high;
    std::uint32_t right = static_cast<std::uint32_t>(half + i) + low;
    for (std::uint32_t block = 0; block < 5; ++block) {
      for (const int rotation : kRotations[block % 2]) {
        left += right;
        right = left ^ std::rotl(right, rotation);
      }
      left += keys[(block + 1) % 3];
      right += keys[(block + 2) % 3] + block + 1;
    }
    noise[i] = normal(left);
    noise[half + i] = normal(right);
  }
  return noise;
}

}  // namespace gufo::models::ace_music_flash
