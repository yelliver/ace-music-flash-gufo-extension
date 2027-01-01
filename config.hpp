#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_CONFIG_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_CONFIG_HPP_

#include <filesystem>
#include <string>
#include <string_view>

namespace gufo::models::ace_music_flash {

/// A released snapshot: config.json names the model.
[[nodiscard]] bool ProbeAceMusicFlash(std::string_view model_root);
/// The snapshot has every file this extension reads, with the shapes it is
/// written for. Reads no weights.
[[nodiscard]] bool ResolveAceMusicFlash(std::string_view model_root,
                                        std::string* error);

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_CONFIG_HPP_
