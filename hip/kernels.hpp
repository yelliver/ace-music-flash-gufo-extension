#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_HIP_KERNELS_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_HIP_KERNELS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "ops.hpp"
#include "packed.hpp"

namespace gufo::models::ace_music_flash::hip {

// The kernels behind the operators of ops.hpp with the same names and
// contracts. Launchers throw std::runtime_error on a HIP failure.

void LaunchWiden(const std::uint16_t* x, float* y, std::size_t count,
                 hipStream_t stream);
/// Rounds to nearest even; FP16 saturates at its largest value.
void LaunchNarrowBf16(const float* x, std::uint16_t* y, std::size_t count,
                      hipStream_t stream);
void LaunchNarrowF16(const float* x, std::uint16_t* y, std::size_t count,
                     hipStream_t stream);
/// The FP32 matrix behind a packed one.
void LaunchUnpack(const PackedMatrix& w, float* y, hipStream_t stream);
/// The matrix product with one row: `y[o] = sum_i w[o][i] x[i]`.
void LaunchGemv(const Matrix& w, const float* x, float* y, bool accumulate,
                hipStream_t stream);
/// Up to four such products of the same input in one launch, all BF16 with a
/// multiple of eight inputs.
constexpr std::size_t kGemvGroup = 4;
struct GemvGroup {
  const std::uint16_t* w[kGemvGroup];
  float* y[kGemvGroup];
  unsigned outputs[kGemvGroup];
};
void LaunchGemvGroup(const GemvGroup& group, const float* x,
                     std::size_t inputs, bool accumulate, hipStream_t stream);
/// The same for packed matrices.
struct PackedGroup {
  PackedMatrix w[kGemvGroup];
  float* y[kGemvGroup];
  unsigned blocks[kGemvGroup];
};
void LaunchGemvPacked(PackedGroup group, const float* x, bool accumulate,
                      hipStream_t stream);
void LaunchGather(const Matrix& table, const std::int32_t* ids,
                  std::size_t rows, float* y, hipStream_t stream);
void LaunchAddBias(float* y, std::size_t rows, std::size_t cols,
                   const float* bias, hipStream_t stream);
void LaunchAdd(float* y, const float* x, float scale, std::size_t count,
               hipStream_t stream);
void LaunchRmsNorm(const float* x, const float* gain, float* y,
                   std::size_t rows, std::size_t cols, float eps,
                   hipStream_t stream);
void LaunchAddRmsNorm(float* x, const float* h, const float* gain, float* y,
                      std::size_t rows, std::size_t cols, float eps,
                      hipStream_t stream);
void LaunchRmsNormSilu(float* y, const float* gain, const float* gate,
                       std::size_t rows, std::size_t cols, float eps,
                       hipStream_t stream);
void LaunchRmsNormRope(const float* x, std::size_t x_pitch, const float* gain,
                       float* y, const Ops::HeadShape& shape, float eps,
                       hipStream_t stream);
void LaunchMulSilu(float* y, const float* gate, std::size_t count,
                   hipStream_t stream);
void LaunchMulSigmoid(float* y, const float* gate, std::size_t gate_pitch,
                      std::size_t rows, std::size_t cols, hipStream_t stream);
void LaunchSilu(float* x, std::size_t count, hipStream_t stream);
void LaunchCopyColumns(const float* x, std::size_t x_pitch, float* y,
                       std::size_t y_pitch, std::size_t rows, std::size_t cols,
                       hipStream_t stream);
void LaunchTranspose(const float* x, float* y, std::size_t count, std::size_t a,
                     std::size_t b, hipStream_t stream);
void LaunchReverseRows(const float* x, float* y, std::size_t rows,
                       std::size_t cols, hipStream_t stream);
void LaunchInject(const float* state, const float* decay, const float* write,
                  float epsilon, float* h, std::size_t rows, std::size_t cols,
                  hipStream_t stream);
void LaunchScaleColumns(const float* x, const float* scale, float* y,
                        std::size_t rows, std::size_t cols, hipStream_t stream);
void LaunchCausalConvSilu(const float* x, const float* w, float* history,
                          float* y, std::size_t rows, std::size_t cols,
                          hipStream_t stream);
/// `shape.dim` must be 128. `pre` holds four floats per row and head; the
/// launch fills them with the state-independent factors before the
/// recurrence reads them.
void LaunchDeltaRule(const float* qkv, const float* beta, const float* decay,
                     const float* rate, const float* bias, float* state,
                     float* y, float* pre, const DeltaShape& shape,
                     hipStream_t stream);
/// Attention of one query row in one launch. False, without launching, when
/// the keys do not fit the group memory.
[[nodiscard]] bool LaunchRowAttention(const float* q, const float* k,
                                      const float* v, float* y,
                                      const AttentionShape& shape,
                                      std::size_t reach, hipStream_t stream);
/// The scaled scores `[heads][kv_rows]` of one query row.
void LaunchRowScores(const float* q, const float* k, float* scores,
                     const AttentionShape& shape, hipStream_t stream);
/// The value sums of one query row; `shape.dim` is at most 256.
void LaunchRowValues(const float* scores, const float* v, float* y,
                     const AttentionShape& shape, hipStream_t stream);
/// Softmax in place over the first `reach + step * r` of the `cols` columns
/// of each row `r` in `[heads][rows][cols]`; the others become zero.
void LaunchSoftmax(float* x, std::size_t heads, std::size_t rows,
                   std::size_t cols, std::size_t reach, std::size_t step,
                   hipStream_t stream);
void LaunchSnake(float* x, const float* alpha, const float* inverse_beta,
                 ImageShape shape, std::size_t channels, bool per_channel,
                 hipStream_t stream);

/// A convolution, or its transpose, as patches of input pixels.
struct PatchShape {
  ImageShape input;
  /// Output pixels per input pixel; one unless `transposed`.
  ImageShape stride;
  ImageShape kernel;
  ImageShape pad;
  std::size_t channels;
  bool transposed;
};
/// The inputs of the output pixels `[first, first + pixels)` side by side:
/// `y` is `[pixels][kernel.time][kernel.frequency][channels]`, with zeros
/// where a tap falls outside the image or between transposed inputs.
void LaunchPatches(const float* x, float* y, const PatchShape& shape,
                   std::size_t first, std::size_t pixels, hipStream_t stream);
/// The same in FP16, saturated.
void LaunchPatchesF16(const float* x, std::uint16_t* y, const PatchShape& shape,
                      std::size_t first, std::size_t pixels,
                      hipStream_t stream);
/// The decoder's final convolution: seven by seven, pad three, stride one,
/// exactly two outputs and `channels` a multiple of eight. `x` and `w` are
/// FP16; the bias joins the finished sums.
void LaunchOutputConvF16(const std::uint16_t* x, const std::uint16_t* w,
                         const float* bias, ImageShape shape,
                         std::size_t channels, float* y, hipStream_t stream);
void LaunchAddUpsampled(const float* x, ImageShape shape, std::size_t channels,
                        ImageShape stride, float* y, hipStream_t stream);

}  // namespace gufo::models::ace_music_flash::hip

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_HIP_KERNELS_HPP_
