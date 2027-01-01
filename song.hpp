#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_SONG_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_SONG_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "language_model.hpp"
#include "protocol.hpp"
#include "sampler.hpp"

namespace gufo::models::ace_music_flash {

/// What the song writer needs from the language model and its tokenizer.
class TokenModel {
public:
  virtual ~TokenModel() = default;
  virtual void Reset() = 0;
  virtual void Append(std::span<const std::int32_t> ids) = 0;
  virtual std::vector<float> Score(std::span<const TokenRange> ranges) = 0;
  [[nodiscard]] virtual std::size_t context() const = 0;
};
class TextCodec {
public:
  virtual ~TextCodec() = default;
  [[nodiscard]] virtual std::vector<std::uint32_t> Encode(
      std::string_view text) const = 0;
  [[nodiscard]] virtual std::string Decode(
      std::span<const std::uint32_t> ids) const = 0;
};

/// The ids the stages are built on.
struct TokenIds {
  std::uint32_t text_end;   ///< `<|endoftext|>`; text ids lie below it.
  std::uint32_t turn_end;   ///< `<|im_end|>`
  std::uint32_t think_end;  ///< `</think>`
  std::uint32_t music;      ///< `<|00000|>`, the first of 32768.
};
inline constexpr std::uint32_t kMusicTokens = 32768;

struct SongRequest {
  std::string caption;
  std::string lyrics;
  std::string language;
  /// Plays this ABC score instead of writing one.
  std::string score;
  /// The song's length; the model chooses it otherwise.
  std::optional<double> seconds;
  bool write_score{true};
  /// Stop after the score.
  bool plan_only{false};
  std::uint64_t seed{0};
};

struct Song {
  std::string plan;
  std::string score;
  Condition condition;
  /// Music tokens from 0 to 32767, 25 per second.
  std::vector<std::int32_t> tokens;
  bool truncated{false};
};

/// Writes the plan, the score and the music tokens of one song.
class SongWriter {
public:
  /// `stage` is "plan", "score" or "music". Returning false cancels.
  using Progress =
      std::function<bool(std::string_view stage, std::size_t tokens)>;

  SongWriter(TokenModel& model, const TextCodec& codec, TokenIds ids)
      : model_(model), codec_(codec), ids_(ids) {}

  /// Returns nothing when cancelled. Throws std::runtime_error when the model
  /// does not produce a usable song.
  [[nodiscard]] std::optional<Song> Write(const SongRequest& request,
                                          const Progress& progress);

private:
  enum class End { kStop, kLength, kRepeat, kCancelled };
  struct Stage {
    std::string_view name;
    std::vector<TokenRange> ranges;
    Sampling sampling;
    std::vector<std::uint32_t> stops;
    std::string_view stop_text;
    /// A run of one token this long ends the stage; 0 allows any.
    std::size_t repeat_limit;
  };

  End Sample(const Stage& stage, const std::vector<std::uint32_t>& prefix,
             std::vector<std::uint32_t>& ids, std::size_t limit,
             std::uint64_t seed, const Progress& progress);
  /// Puts exactly `ids` into the model, keeping what it already holds.
  void Feed(std::span<const std::uint32_t> ids);
  bool WritePlan(const SongRequest& request, const std::string& chat,
                 const PlanValues& given, const Progress& progress, Song& song);
  bool WriteScore(const SongRequest& request, const std::string& chat,
                  const PlanValues& given, const Progress& progress,
                  Song& song);
  bool WriteMusic(const SongRequest& request, const std::string& prompt,
                  const Progress& progress, Song& song);

  TokenModel& model_;
  const TextCodec& codec_;
  TokenIds ids_;
  std::vector<std::uint32_t> held_;
};

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_SONG_HPP_
