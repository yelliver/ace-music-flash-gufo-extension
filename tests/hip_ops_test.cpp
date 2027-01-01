// Every operator on random inputs: hip/hip_ops.cpp against tests/cpu_ops.cpp.
// Needs a GPU and no model. An argument keeps the operators whose name
// contains it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "ops.hpp"
#include "tests/cpu_ops.hpp"
#if defined(ACE_MUSIC_FLASH_TEST_HIP)
#include "hip/hip_ops.hpp"
#include "packed.hpp"
#endif

using namespace gufo::models::ace_music_flash;

namespace {

int failures = 0;
std::string wanted;
std::mt19937 generator(11);

std::vector<float> Random(std::size_t count, float scale = 1.0F) {
  std::normal_distribution<float> normal(0.0F, scale);
  std::vector<float> values(count);
  for (float& value : values)
    value = normal(generator);
  return values;
}
std::vector<std::uint16_t> RandomBf16(std::size_t count) {
  std::vector<std::uint16_t> values;
  for (const float value : Random(count)) {
    std::uint32_t bits = 0;
    std::copy_n(reinterpret_cast<const char*>(&value), 4,
                reinterpret_cast<char*>(&bits));
    values.push_back(static_cast<std::uint16_t>(bits >> 16U));
  }
  return values;
}

/// Runs `body` with both implementations; it returns what to compare.
using Body = std::function<std::vector<float>(Ops&)>;
void Compare(Ops& device, Ops& host, const std::string& label,
             const Body& body, double limit = 2e-5) {
  if (label.find(wanted) == std::string::npos)
    return;
  try {
    const std::vector<float> actual = body(device);
    const std::vector<float> expected = body(host);
    double error = 0.0;
    double norm = 1e-30;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      error += std::pow(static_cast<double>(actual[i]) - expected[i], 2);
      norm += std::pow(static_cast<double>(expected[i]), 2);
    }
    const double relative = std::sqrt(error / norm);
    const bool ok = relative <= limit;  // false for NaN too
    std::printf("%s %-34s %.2g\n", ok ? "ok  " : "FAIL", label.c_str(),
                relative);
    std::fflush(stdout);
    failures += ok ? 0 : 1;
  } catch (const std::exception& exception) {
    std::printf("FAIL %s: %s\n", label.c_str(), exception.what());
    ++failures;
  }
}

std::vector<float> Read(Ops& ops, const Buffer& buffer) {
  std::vector<float> values(buffer.size());
  ops.Download(values.data(), buffer.get(), values.size() * sizeof(float));
  return values;
}
std::vector<float> Join(std::vector<float> a, const std::vector<float>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

void Run(Ops& device, Ops& host) {
  const auto compare = [&](const std::string& label, const Body& body,
                           double limit = 2e-5) {
    Compare(device, host, label, body, limit);
  };
  for (const std::size_t rows : {1, 2, 37})
    for (const bool bf16 : {false, true})
      for (const bool accumulate : {false, true}) {
        const auto x = Random(rows * 300);
        const auto y = Random(rows * 70);
        const auto w = Random(70 * 300);
        const auto half = RandomBf16(70 * 300);
        compare("product " + std::to_string(rows) + (bf16 ? " bf16" : "") +
                    (accumulate ? " added" : ""),
                [&](Ops& ops) {
                  const Buffer in(ops, x);
                  Buffer out(ops, y);
                  const Buffer full(ops, w);
                  const DeviceArray<std::uint16_t> narrow(ops, half);
                  ops.MatMul(in.get(), rows,
                             bf16 ? Matrix{narrow.get(), 70, 300,
                                           Storage::kBf16}
                                  : Matrix{full.get(), 70, 300, Storage::kF32},
                             out.get(), accumulate);
                  return Read(ops, out);
                });
      }
  for (const std::size_t rows : {1, 3})
    for (const std::size_t inputs : {8, 2048, 2056}) {
      const auto x = Random(rows * inputs);
      const auto first = RandomBf16(33 * inputs);
      const auto second = RandomBf16(16 * inputs);
      compare("products " + std::to_string(rows) + " of " +
                  std::to_string(inputs),
              [&](Ops& ops) {
                const Buffer in(ops, x);
                const DeviceArray<std::uint16_t> a(ops, first);
                const DeviceArray<std::uint16_t> b(ops, second);
                Buffer y(ops, rows * 33);
                Buffer z(ops, rows * 16);
                const Product products[] = {
                    {{a.get(), 33, inputs, Storage::kBf16}, y.get()},
                    {{b.get(), 16, inputs, Storage::kBf16}, z.get()}};
                ops.MatMulEach(in.get(), rows, products);
                ops.MatMul(in.get(), rows, products[1].w, z.get(), true);
                return Join(Read(ops, y), Read(ops, z));
              });
    }
  for (const std::size_t rows : {1, 3})
    for (const std::size_t inputs : {8, 776}) {
      const auto x = Random(rows * inputs);
      auto values = Random(53 * inputs, 0.02F);
      // Some weights only fit as escapes.
      for (std::size_t i = 0; i < values.size(); i += 7)
        values[i] *= 1e-7F;
      compare("packed products " + std::to_string(rows) + " of " +
                  std::to_string(inputs),
              [&](Ops& ops) {
                const Buffer in(ops, x);
                const auto pack = [&](std::size_t first, std::size_t outputs) {
                  return Buffer(
                      ops, PackBf16(inputs, outputs,
                                    [&](std::size_t o, std::size_t i) {
                                      return values[(first + o) * inputs + i];
                                    }));
                };
                const Buffer a = pack(0, 37);
                const Buffer b = pack(37, 16);
                Buffer y(ops, rows * 37);
                Buffer z(ops, rows * 16);
                const Product products[] = {
                    {{a.get(), 37, inputs, Storage::kPacked}, y.get()},
                    {{b.get(), 16, inputs, Storage::kPacked}, z.get()}};
                ops.MatMulEach(in.get(), rows, products);
                ops.MatMul(in.get(), rows, products[1].w, z.get(), true);
                return Join(Read(ops, y), Read(ops, z));
              });
    }
  constexpr std::size_t kRows = 41;
  constexpr std::size_t kCols = 384;
  const auto x = Random(kRows * kCols);
  const auto gate = Random(kRows * kCols, 3.0F);
  const auto column = Random(kCols);
  const auto table = RandomBf16(50 * kCols);
  const std::vector<std::int32_t> ids{0, 49, 7, 7, 31};
  compare("gather", [&](Ops& ops) {
    const DeviceArray<std::uint16_t> rows(ops, table);
    Buffer y(ops, ids.size() * kCols);
    ops.Gather({rows.get(), 50, kCols, Storage::kBf16}, ids, y.get());
    return Read(ops, y);
  });
  /// An operator that changes `y`, given `x` and a row of columns.
  const auto change = [&](const std::string& label, auto apply) {
    compare(label, [&](Ops& ops) {
      const Buffer in(ops, x);
      Buffer y(ops, gate);
      const Buffer c(ops, column);
      apply(ops, in.get(), y.get(), c.get());
      return Read(ops, y);
    });
  };
  change("add bias", [](Ops& ops, auto*, float* y, auto* c) {
    ops.AddBias(y, kRows, kCols, c);
  });
  change("add", [](Ops& ops, auto* in, float* y, auto*) {
    ops.Add(y, in, -0.5F, kRows * kCols);
  });
  change("rms norm in place", [](Ops& ops, auto*, float* y, auto* c) {
    ops.RmsNorm(y, c, y, kRows, kCols, 1e-6F);
  });
  change("silu gate", [](Ops& ops, auto* in, float* y, auto*) {
    ops.MulSilu(y, in, kRows * kCols);
  });
  change("sigmoid gate", [](Ops& ops, auto* in, float* y, auto*) {
    ops.MulSigmoid(y, in + 3, kCols, kRows, 128);
  });
  change("norm and silu gate", [](Ops& ops, auto* in, float* y, auto* c) {
    ops.RmsNormSilu(y, c, in, kRows * 3, 128, 1e-6F);
  });
  compare("add and norm", [&](Ops& ops) {
    Buffer sum(ops, x);
    const Buffer h(ops, gate);
    const Buffer c(ops, column);
    Buffer y(ops, x.size());
    ops.AddRmsNorm(sum.get(), h.get(), c.get(), y.get(), kRows, kCols, 1e-6F);
    return Join(Read(ops, sum), Read(ops, y));
  });
  change("silu", [](Ops& ops, auto*, float* y, auto*) {
    ops.Silu(y, kRows * kCols);
  });
  change("copy columns", [](Ops& ops, auto* in, float* y, auto*) {
    ops.CopyColumns(in + 5, kCols, y + 9, 100, kRows, 77);
  });
  change("transpose", [](Ops& ops, auto* in, float* y, auto*) {
    ops.Transpose(in, y, kRows, 48, 8);
  });
  change("reverse", [](Ops& ops, auto* in, float* y, auto*) {
    ops.ReverseRows(in, y, kRows, kCols);
  });
  change("scale columns", [](Ops& ops, auto* in, float* y, auto* c) {
    ops.ScaleColumns(in, c, y, kRows, kCols);
  });
  for (const float epsilon : {0.0F, 1e-6F})
    change("loop boundary", [epsilon](Ops& ops, auto* in, float* y, auto* c) {
      ops.Inject(y, c, in, epsilon, y, kRows, kCols);
    });
  const Ops::HeadShape turned{kRows, 3, 128, 64, 1000, 1e7F};
  change("norm and rope in place", [&](Ops& ops, auto*, float* y, auto* c) {
    ops.RmsNormRope(y, 128, c, y, turned, 1e-6F);
  });
  change("norm and rope", [&](Ops& ops, auto* in, float* y, auto* c) {
    ops.RmsNormRope(in, 64, c, y, turned, 1e-6F);
  });

  for (const std::size_t rows : {1, 2, 3, 41}) {
    const auto w = Random(4 * kCols);
    const auto past = Random(3 * kCols);
    compare("causal convolution " + std::to_string(rows), [&](Ops& ops) {
      const Buffer in(ops, x);
      const Buffer taps(ops, w);
      Buffer history(ops, past);
      Buffer y(ops, rows * kCols);
      ops.CausalConvSilu(in.get(), taps.get(), history.get(), y.get(), rows,
                         kCols);
      return Join(Read(ops, y), Read(ops, history));
    });
  }
  for (const std::size_t rows : {1, 200}) {
    constexpr std::size_t kHeads = 4;
    const auto qkv = Random(rows * 3 * kHeads * 128);
    const auto a = Random(rows * kHeads);
    const auto b = Random(rows * kHeads);
    const auto start = Random(kHeads * 128 * 128, 0.1F);
    const std::vector<float> rate{0.02F, 0.1F, 1.0F, 5.0F};
    const auto bias = Random(kHeads);
    compare("delta rule " + std::to_string(rows), [&](Ops& ops) {
      const Buffer in(ops, qkv);
      const Buffer beta(ops, a);
      const Buffer decay(ops, b);
      Buffer state(ops, start);
      Buffer y(ops, rows * kHeads * 128);
      const Buffer rates(ops, rate);
      const Buffer shift(ops, bias);
      ops.DeltaRule(in.get(), beta.get(), decay.get(), rates.get(),
                    shift.get(), state.get(), y.get(), {rows, kHeads, 128});
      return Join(Read(ops, y), Read(ops, state));
    }, 1e-4);
  }
  struct Case {
    std::size_t rows, kv_rows, heads, kv_heads, dim;
    bool causal;
  };
  // 1025 rows leave a remainder of one after a full pass.
  for (const Case& c : {Case{1, 1, 8, 2, 256, true},
                        Case{1, 60, 8, 2, 256, true},
                        Case{30, 60, 8, 2, 256, true},
                        Case{1025, 1025, 8, 2, 256, true},
                        Case{45, 45, 8, 2, 256, false},
                        Case{45, 16, 16, 16, 128, false}}) {
    const auto q = Random(c.rows * c.heads * c.dim, 0.5F);
    const auto k = Random(c.kv_rows * c.kv_heads * c.dim, 0.5F);
    const auto v = Random(c.kv_rows * c.kv_heads * c.dim);
    compare("attention " + std::to_string(c.rows) + " x " +
                std::to_string(c.kv_rows) + (c.causal ? " causal" : ""),
            [&](Ops& ops) {
              const Buffer query(ops, q);
              const Buffer key(ops, k);
              const Buffer value(ops, v);
              Buffer y(ops, q.size());
              ops.Attention(
                  query.get(), key.get(), value.get(), y.get(),
                  {c.rows, c.kv_rows, c.heads, c.kv_heads, c.dim, c.causal});
              return Read(ops, y);
            }, 1e-4);
  }

  constexpr ImageShape kImage{6, 8};
  constexpr std::size_t kIn = 24;
  constexpr std::size_t kOut = 20;
  const auto image = Random(6 * 8 * kIn);
  const auto bias = Random(kOut);
  for (const bool per_channel : {false, true}) {
    const auto alpha = Random(per_channel ? kIn : 8);
    const auto beta = Random(per_channel ? kIn : 8);
    compare(per_channel ? "snake per channel" : "snake per bin",
            [&](Ops& ops) {
              Buffer y(ops, image);
              const Buffer a(ops, alpha);
              const Buffer b(ops, beta);
              ops.Snake(y.get(), a.get(), b.get(), kImage, kIn, per_channel);
              return Read(ops, y);
            });
  }
  for (const std::size_t kernel : {3, 7}) {
    const auto w = Random(kOut * kernel * kernel * kIn);
    compare("convolution " + std::to_string(kernel), [&](Ops& ops) {
      const Buffer in(ops, image);
      const Buffer weight(ops, w);
      const Buffer b(ops, bias);
      Buffer y(ops, 6 * 8 * kOut);
      ops.Conv2d(in.get(), kImage, kIn, weight.get(), b.get(), kernel, kOut,
                 y.get());
      return Read(ops, y);
    });
  }
  for (const ImageShape stride :
       {ImageShape{1, 1}, ImageShape{2, 2}, ImageShape{1, 2},
        ImageShape{1, 4}}) {
    const auto w = Random(kOut * TransposedKernel(stride.time) *
                          TransposedKernel(stride.frequency) * kIn);
    const std::size_t pixels = 6 * 8 * stride.time * stride.frequency;
    const std::string name =
        std::to_string(stride.time) + "x" + std::to_string(stride.frequency);
    compare("transposed convolution " + name, [&](Ops& ops) {
      const Buffer in(ops, image);
      const Buffer weight(ops, w);
      const Buffer b(ops, bias);
      Buffer y(ops, pixels * kOut);
      ops.ConvTranspose2d(in.get(), kImage, kIn, weight.get(), b.get(), stride,
                          kOut, y.get());
      return Read(ops, y);
    });
    const auto base = Random(pixels * kIn);
    compare("upsample " + name, [&](Ops& ops) {
      const Buffer in(ops, image);
      Buffer y(ops, base);
      ops.AddUpsampled(in.get(), kImage, kIn, stride, y.get());
      return Read(ops, y);
    });
  }
}

/// The paths that round their inputs: near the FP32 result, and not equal to
/// what the same device gives in FP32, or they did not run.
void RunOfficial(Ops& device, Ops& full, Ops& host) {
  const auto near = [&](const std::string& label, const Body& body,
                        double limit) {
    if (label.find(wanted) == std::string::npos)
      return;
    Compare(device, host, label, body, limit);
    if (body(device) == body(full)) {
      std::printf("FAIL %s used FP32\n", label.c_str());
      ++failures;
    }
  };
  constexpr std::size_t kRows = 70;
  const auto x = Random(kRows * 304);
  const auto w = RandomBf16(90 * 304);
  const auto start = Random(kRows * 90);
  near("official BF16 products", [&](Ops& ops) {
    const Buffer in(ops, x);
    const DeviceArray<std::uint16_t> weight(ops, w);
    const Matrix matrix{weight.get(), 90, 304, Storage::kBf16};
    Buffer y(ops, start);
    Buffer z(ops, kRows * 90);
    const Product products[] = {{matrix, z.get()}};
    ops.MatMul(in.get(), kRows, matrix, y.get(), true);
    ops.MatMulEach(in.get(), kRows, products);
    return Join(Read(ops, y), Read(ops, z));
  }, 1e-2);
  constexpr ImageShape kImage{10, 16};
  constexpr std::size_t kIn = 24;
  constexpr std::size_t kOut = 20;
  const auto image = Random(10 * 16 * kIn);
  const auto bias = Random(kOut);
  const auto taps = Random(kOut * 9 * kIn);
  near("official FP16 convolution", [&](Ops& ops) {
    const Buffer in(ops, image);
    const Buffer weight(ops, taps);
    const Buffer b(ops, bias);
    Buffer y(ops, 10 * 16 * kOut);
    ops.Conv2d(in.get(), kImage, kIn, weight.get(), b.get(), 3, kOut, y.get());
    return Read(ops, y);
  }, 1e-3);
  // The shape the decoder's final convolution takes: two outputs, seven by
  // seven, which the device answers from the image instead of patches.
  constexpr std::size_t kDeep = 96;
  const auto deep = Random(6 * 8 * kDeep);
  const auto deep_taps = Random(2 * 49 * kDeep);
  const auto deep_bias = Random(2);
  near("official FP16 output convolution", [&](Ops& ops) {
    const Buffer in(ops, deep);
    const Buffer weight(ops, deep_taps);
    const Buffer b(ops, deep_bias);
    Buffer y(ops, 6 * 8 * 2);
    ops.Conv2d(in.get(), ImageShape{6, 8}, kDeep, weight.get(), b.get(), 7, 2,
               y.get());
    return Read(ops, y);
  }, 1e-3);
  {
    // The exact shape of the decoder's final convolution, against the patch
    // path on the same device: the two agree up to the rounding of the
    // direct path's FP16 inputs, and garbage would show at once.
    constexpr std::string_view kLabel = "official FP16 big output convolution";
    if (kLabel.find(wanted) != std::string_view::npos) {
#if defined(ACE_MUSIC_FLASH_EMULATED)
      constexpr ImageShape kBig{32, 128};  // the real size takes minutes here
#else
      constexpr ImageShape kBig{512, 2048};
#endif
      const auto big = Random(kBig.time * kBig.frequency * 128);
      const auto big_taps = Random(2 * 49 * 128);
      const auto big_bias = Random(2);
      const Body body = [&](Ops& ops) {
        const Buffer in(ops, big);
        const Buffer weight(ops, big_taps);
        const Buffer b(ops, big_bias);
        Buffer y(ops, kBig.time * kBig.frequency * 2);
        ops.Conv2d(in.get(), kBig, 128, weight.get(), b.get(), 7, 2, y.get());
        return Read(ops, y);
      };
      const std::vector<float> actual = body(device);
      const std::vector<float> expected = body(full);
      double error = 0.0;
      double norm = 1e-30;
      for (std::size_t i = 0; i < expected.size(); ++i) {
        error += std::pow(static_cast<double>(actual[i]) - expected[i], 2);
        norm += std::pow(static_cast<double>(expected[i]), 2);
      }
      const double relative = std::sqrt(error / norm);
      const bool ok = relative <= 5e-3;
      std::printf("%s %-34s %.2g\n", ok ? "ok  " : "FAIL",
                  std::string(kLabel).c_str(), relative);
      std::fflush(stdout);
      failures += ok ? 0 : 1;
    }
  }
  for (const ImageShape stride : {ImageShape{2, 2}, ImageShape{1, 4}}) {
    const auto up = Random(kOut * TransposedKernel(stride.time) *
                           TransposedKernel(stride.frequency) * kIn);
    near("official FP16 upsampling " + std::to_string(stride.frequency),
         [&](Ops& ops) {
           const Buffer in(ops, image);
           const Buffer weight(ops, up);
           const Buffer b(ops, bias);
           Buffer y(ops, 10 * 16 * stride.time * stride.frequency * kOut);
           ops.ConvTranspose2d(in.get(), kImage, kIn, weight.get(), b.get(),
                               stride, kOut, y.get());
           return Read(ops, y);
         }, 1e-3);
  }
}

/// The transposed convolution by its definition, every input pixel adding a
/// scaled kernel to the output, and the plain one as its adjoint: both
/// implementations above share the reading that patches of inputs are enough.
void CheckConvolutions(Ops& ops) {
  constexpr std::size_t kTime = 3;
  constexpr std::size_t kBins = 4;
  constexpr std::size_t kIn = 2;
  constexpr std::size_t kOut = 3;
  for (const ImageShape stride : {ImageShape{1, 1}, ImageShape{2, 2},
                                  ImageShape{1, 2}, ImageShape{1, 4}}) {
    const std::size_t kernel_t = TransposedKernel(stride.time);
    const std::size_t kernel_f = TransposedKernel(stride.frequency);
    const auto pad_t = static_cast<long>((kernel_t - stride.time) / 2);
    const auto pad_f = static_cast<long>((kernel_f - stride.frequency) / 2);
    const auto times = static_cast<long>(kTime * stride.time);
    const auto bins = static_cast<long>(kBins * stride.frequency);
    const auto x = Random(kTime * kBins * kIn);
    const auto w = Random(kOut * kernel_t * kernel_f * kIn);
    std::vector<float> wide(static_cast<std::size_t>(times * bins) * kOut);
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t j = 0; j < w.size(); ++j) {
        if (j % kIn != i % kIn)
          continue;
        const std::size_t pixel = i / kIn;
        const std::size_t tap = j / kIn;
        const long t = static_cast<long>(pixel / kBins * stride.time +
                                         tap / kernel_f % kernel_t) - pad_t;
        const long f = static_cast<long>(pixel % kBins * stride.frequency +
                                         tap % kernel_f) - pad_f;
        if (t >= 0 && t < times && f >= 0 && f < bins)
          wide[static_cast<std::size_t>(t * bins + f) * kOut +
               tap / (kernel_t * kernel_f)] += x[i] * w[j];
      }
    const Buffer in(ops, x);
    const Buffer weight(ops, w);
    const Buffer bias(ops, kOut);
    Buffer y(ops, wide.size());
    ops.ConvTranspose2d(in.get(), {kTime, kBins}, kIn, weight.get(), bias.get(),
                        stride, kOut, y.get());
    const std::vector<float> actual = Read(ops, y);
    double worst = 0.0;
    for (std::size_t i = 0; i < wide.size(); ++i)
      worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - wide[i]));
    if (stride.time == 1 && stride.frequency == 1) {
      // With stride 1 the plain convolution is the same with a turned kernel.
      std::vector<float> turned(w.size());
      for (std::size_t o = 0; o < kOut; ++o)
        for (std::size_t tap = 0; tap < 9; ++tap)
          for (std::size_t c = 0; c < kIn; ++c)
            turned[(o * 9 + 8 - tap) * kIn + c] = w[(o * 9 + tap) * kIn + c];
      const Buffer other(ops, turned);
      ops.Conv2d(in.get(), {kTime, kBins}, kIn, other.get(), bias.get(), 3,
                 kOut, y.get());
      const std::vector<float> plain = Read(ops, y);
      for (std::size_t i = 0; i < wide.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(plain[i]) - wide[i]));
    }
    const bool ok = worst < 1e-5;
    std::printf("%s convolution by definition %zux%zu %.2g\n",
                ok ? "ok  " : "FAIL", stride.time, stride.frequency, worst);
    failures += ok ? 0 : 1;
  }
}

}  // namespace

int main(int argc, char** argv) {
  wanted = argc > 1 ? argv[1] : "";
  try {
    const auto host = MakeCpuOps();
#if defined(ACE_MUSIC_FLASH_TEST_HIP)
    const auto device = hip::MakeHipOps(hip::Numerics::kF32);
    RunOfficial(*hip::MakeHipOps(), *device, *host);
#else
    // Without a GPU this only shows that the test itself runs.
    const auto device = MakeCpuOps();
#endif
    Run(*device, *host);
    CheckConvolutions(*host);
    CheckConvolutions(*device);
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
  return failures == 0 ? 0 : 1;
}
