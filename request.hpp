#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_REQUEST_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_REQUEST_HPP_

#include <cstdint>
#include <gufo/ext/experimental/audio_generation.hpp>
#include <string>

#include "song.hpp"

namespace gufo::models::ace_music_flash {

inline constexpr int kDefaultSteps = 16;

[[nodiscard]] ext::experimental::AudioGenerationCapabilities Capabilities();

/// Checks `request` and fills `song`, all but its seed when none was given.
/// Returns false with the offending field and a message.
[[nodiscard]] bool MapRequest(
    const ext::experimental::AudioGenerationRequest& request, SongRequest* song,
    int* steps, std::string* field, std::string* error);

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_REQUEST_HPP_
