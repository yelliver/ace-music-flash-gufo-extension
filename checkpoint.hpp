#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_CHECKPOINT_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_CHECKPOINT_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/platform/mapped_file.hpp>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ops.hpp"
#include "packed.hpp"

namespace gufo::models::ace_music_flash {

/// One mapped safetensors file. The readers throw std::runtime_error for a
/// missing tensor or one of another type or shape; `shape` may leave out
/// trailing dimensions of one.
class Checkpoint {
public:
  explicit Checkpoint(const std::filesystem::path& path);

  [[nodiscard]] bool Contains(std::string_view name) const {
    return tensors_.contains(name);
  }
  /// The values as FP32, widened from BF16 when stored so.
  [[nodiscard]] std::vector<float> Floats(
      std::string_view name, std::initializer_list<std::size_t> shape) const;
  /// The stored BF16 values.
  [[nodiscard]] std::span<const std::uint16_t> Bf16(
      std::string_view name, std::initializer_list<std::size_t> shape) const;

private:
  struct Tensor {
    std::vector<std::uint64_t> shape;
    bool bf16;
    const std::uint8_t* data;
    std::size_t bytes;
  };
  const Tensor& Require(std::string_view name,
                        std::initializer_list<std::size_t> shape) const;

  std::string path_;
  platform::ReadOnlyMappedFile file_;
  std::map<std::string, Tensor, std::less<>> tensors_;
};

[[nodiscard]] float WidenBf16(std::uint16_t value);

/// A BF16 matrix on the device, packed to 12 bits when `packed`.
class Bf16Matrix {
public:
  Bf16Matrix() = default;
  Bf16Matrix(Ops& ops, const Checkpoint& checkpoint, std::string_view name,
             std::size_t outputs, std::size_t inputs, bool packed = false)
      : outputs_(outputs), inputs_(inputs) {
    const auto values = checkpoint.Bf16(name, {outputs, inputs});
    if (packed)
      packed_ = Buffer(ops, PackBf16(inputs, outputs,
                                     [&](std::size_t o, std::size_t i) {
                                       return WidenBf16(
                                           values[o * inputs + i]);
                                     }));
    else
      values_ = DeviceArray<std::uint16_t>(ops, values);
  }

  [[nodiscard]] Matrix get() const {
    if (packed_.size() != 0)
      return {packed_.get(), outputs_, inputs_, Storage::kPacked};
    return Rows(0, outputs_);
  }
  /// The rows `[first, first + count)` of a matrix that is not packed.
  [[nodiscard]] Matrix Rows(std::size_t first, std::size_t count) const {
    return {values_.get() + first * inputs_, count, inputs_, Storage::kBf16};
  }

private:
  DeviceArray<std::uint16_t> values_;
  Buffer packed_;
  std::size_t outputs_{0};
  std::size_t inputs_{0};
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_CHECKPOINT_HPP_
