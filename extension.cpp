#include <gufo/ext/experimental/audio_generation.hpp>
#include <gufo/ext/registry.hpp>

#include "config.hpp"

void ace_music_flash_register(gufo::ext::Registry& registry) {
  (void)registry;
  // The GPU target (provider.cpp) registers the same ID with its factory.
  gufo::ext::experimental::RegisterAudioGenerationProvider({
      .id = "ace-music-flash",
      .probe = &gufo::models::ace_music_flash::ProbeAceMusicFlash,
      .resolve = &gufo::models::ace_music_flash::ResolveAceMusicFlash,
      .create = nullptr,
  });
}
