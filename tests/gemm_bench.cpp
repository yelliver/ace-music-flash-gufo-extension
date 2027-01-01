// Times every hipBLASLt candidate for the shapes that cost most, to choose the
// ranks in hip/planned_gemm.cpp. Needs a GPU, no model, and about 1 GB of
// device memory. Prints the default rank's time and the three fastest.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <utility>
#include <vector>

#include "hip/planned_gemm.hpp"

using gufo::models::ace_music_flash::hip::GemmType;
using gufo::models::ace_music_flash::hip::PlannedGemm;

int main() {
  struct Case {
    const char* name;
    PlannedGemm::Shape shape;
  };
  // The DiT at a 30 s song; decoder passes of 2^25 patch values.
  const Case cases[] = {
      {"DiT gate, up, qkv", {GemmType::kBf16, 6144, 1000, 2048, 6144}},
      {"DiT down", {GemmType::kBf16, 2048, 1000, 6144, 2048}},
      {"DiT z and out", {GemmType::kBf16, 2048, 1000, 2048, 2048}},
      {"DiT small", {GemmType::kBf16, 16, 1000, 2048, 16}},
      {"conv 512 to 512", {GemmType::kF16, 512, 7281, 4608, 512}},
      {"conv 256 to 256", {GemmType::kF16, 256, 14563, 2304, 256}},
      {"conv 256 to 128", {GemmType::kF16, 128, 14563, 2304, 128}},
      {"upsample 256 by 2", {GemmType::kF16, 256, 21845, 1536, 512}},
      {"upsample 256 by 4", {GemmType::kF16, 256, 21845, 1536, 1024}},
      {"upsample 128 by 2", {GemmType::kF16, 128, 43690, 768, 256}},
      {"conv 128 to 2", {GemmType::kF16, 2, 5349, 6272, 2}},
  };
  try {
    hipStream_t stream = nullptr;
    void* memory = nullptr;
    constexpr std::size_t kBytes = std::size_t{1} << 30U;
    if (hipStreamCreate(&stream) != hipSuccess ||
        hipMalloc(&memory, kBytes) != hipSuccess ||
        hipMemset(memory, 0, kBytes) != hipSuccess) {
      std::puts("skip: no usable GPU");
      return 77;
    }
    auto* const bytes = static_cast<char*>(memory);
    const void* const x = bytes;
    const void* const w = bytes + (std::size_t{256} << 20U);
    auto* const y = reinterpret_cast<float*>(bytes + (std::size_t{512} << 20U));
    PlannedGemm gemm;
    for (const Case& item : cases) {
      const auto time = [&](int rank) {
        PlannedGemm::Shape shape = item.shape;
        shape.rank = rank;
        if (!gemm.Has(shape))
          return -1.0;
        double best = 1e9;
        for (int repeat = 0; repeat < 5; ++repeat) {
          (void)hipStreamSynchronize(stream);
          const auto start = std::chrono::steady_clock::now();
          gemm.Run(shape, w, x, 0.0F, y, stream);
          (void)hipStreamSynchronize(stream);
          best = std::min(best, std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - start)
                                    .count());
        }
        return best;
      };
      std::vector<std::pair<double, int>> ranks;
      for (int rank = 0; rank < gemm.Candidates(item.shape); ++rank)
        if (const double ms = time(rank); ms >= 0.0)
          ranks.emplace_back(ms, rank);
      std::sort(ranks.begin(), ranks.end());
      std::printf("%-18s default %.2f ms; fastest", item.name, time(-1));
      for (std::size_t i = 0; i < std::min<std::size_t>(3, ranks.size()); ++i)
        std::printf("  rank %d %.2f ms", ranks[i].second, ranks[i].first);
      std::printf("\n");
      std::fflush(stdout);
    }
    (void)hipFree(memory);
    (void)hipStreamDestroy(stream);
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
  return 0;
}
