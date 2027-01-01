#include "checkpoint.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>
#include <utility>

namespace gufo::models::ace_music_flash {

float WidenBf16(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

Checkpoint::Checkpoint(const std::filesystem::path& path)
    : path_(path.string()) {
  std::string error;
  file_ = platform::ReadOnlyMappedFile::Open(path, &error);
  if (!file_.valid())
    throw std::runtime_error(path_ + ": " +
                             (error.empty() ? "cannot map" : error));
  const auto header =
      safetensors::Parse(std::as_bytes(std::span(file_.data(), file_.size())));
  for (const auto& tensor : header.tensors) {
    // Other types stay out, so asking for one reads as a missing tensor.
    if (tensor.dtype != safetensors::Dtype::kF32 &&
        tensor.dtype != safetensors::Dtype::kBF16)
      continue;
    tensors_.emplace(
        tensor.name,
        Tensor{tensor.shape, tensor.dtype == safetensors::Dtype::kBF16,
               file_.data() + header.payload_offset + tensor.begin,
               static_cast<std::size_t>(tensor.end - tensor.begin)});
  }
}

const Checkpoint::Tensor& Checkpoint::Require(
    std::string_view name, std::initializer_list<std::size_t> shape) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::runtime_error(path_ + ": missing tensor " + std::string(name));
  std::span<const std::uint64_t> stored = found->second.shape;
  while (stored.size() > shape.size() && stored.back() == 1)
    stored = stored.first(stored.size() - 1);
  if (!std::ranges::equal(stored, shape))
    throw std::runtime_error(path_ + ": unexpected shape of tensor " +
                             std::string(name));
  return found->second;
}

std::vector<float> Checkpoint::Floats(
    std::string_view name, std::initializer_list<std::size_t> shape) const {
  const Tensor& tensor = Require(name, shape);
  std::vector<float> values(tensor.bytes / (tensor.bf16 ? 2 : 4));
  if (!tensor.bf16) {
    std::memcpy(values.data(), tensor.data, tensor.bytes);
    return values;
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint16_t raw = 0;
    std::memcpy(&raw, tensor.data + 2 * i, sizeof(raw));
    values[i] = WidenBf16(raw);
  }
  return values;
}

std::span<const std::uint16_t> Checkpoint::Bf16(
    std::string_view name, std::initializer_list<std::size_t> shape) const {
  const Tensor& tensor = Require(name, shape);
  if (!tensor.bf16 || reinterpret_cast<std::uintptr_t>(tensor.data) %
                              alignof(std::uint16_t) !=
                          0)
    throw std::runtime_error(path_ + ": tensor is not aligned BF16: " +
                             std::string(name));
  return {reinterpret_cast<const std::uint16_t*>(tensor.data),
          tensor.bytes / 2};
}

}  // namespace gufo::models::ace_music_flash
