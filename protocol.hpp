#ifndef GUFO_MODELS_ACE_MUSIC_FLASH_PROTOCOL_HPP_
#define GUFO_MODELS_ACE_MUSIC_FLASH_PROTOCOL_HPP_

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ace_music_flash {

// The texts the models were trained on: the language model's prompt and plan,
// the ABC score, and the two text conditions of the DiT.

inline constexpr double kTokensPerSecond = 25.0;
inline constexpr double kMaxSeconds = 600.0;
inline constexpr double kMinAutomaticSeconds = 30.0;
/// Characters of the caption and lyrics with their headings.
inline constexpr std::size_t kMaxPromptCharacters = 4096;

/// `text` without the white space around it.
[[nodiscard]] std::string TrimSpace(std::string_view text);
/// Characters (not bytes) in UTF-8 text.
[[nodiscard]] std::size_t CharacterCount(std::string_view text);
/// No line outside `[section]` tags.
[[nodiscard]] bool IsInstrumental(std::string_view lyrics);
/// The caption and lyrics under their headings, cut at the character limit.
[[nodiscard]] std::string UserPrompt(std::string_view caption,
                                     std::string_view lyrics);
/// The whole chat up to the assistant's turn.
[[nodiscard]] std::string ChatPrompt(std::string_view user, bool write_score);

/// The plan's fields in the order the model writes them.
inline constexpr std::array<std::string_view, 6> kPlanFields = {
    "bpm", "caption", "duration", "keyscale", "language", "timesignature"};
using PlanValues = std::map<std::string, std::string, std::less<>>;

/// The fields of a `<think>...</think>` plan that hold a value. Reads the
/// YAML the model writes: one mapping of plain or quoted scalars, which may
/// wrap. Throws std::runtime_error for anything else.
[[nodiscard]] PlanValues ParsePlan(std::string_view plan);
/// `plan` with one field set to `value`, as written, or added at the end.
[[nodiscard]] std::string SetPlanField(std::string_view plan,
                                       std::string_view key,
                                       std::string_view value);
/// When a field does not read as in `given`: the plan up to there with that
/// field written as given, for the model to go on from.
[[nodiscard]] std::optional<std::string> ForcePlan(std::string_view plan,
                                                   const PlanValues& given);
/// A language code as YAML text; "no" would read as false.
[[nodiscard]] std::string PlanLanguage(std::string_view code);

/// The score up to its last bar line, or empty without a `K:` line and a bar.
[[nodiscard]] std::string CompleteScore(std::string_view score);
/// The key, metre and tempo of a score's header, spelled as in a plan.
[[nodiscard]] PlanValues ScoreValues(std::string_view score);

struct Condition {
  std::string caption;
  std::string lyrics;
  double seconds{0.0};
  /// The plan's bpm, timesignature, keyscale and language.
  PlanValues plan;
};
/// The language line of the lyric condition: the plan's, "zxx" without words,
/// else a guess from the script.
[[nodiscard]] std::string LyricLanguage(const Condition& condition);
[[nodiscard]] std::string PromptText(const Condition& condition);
[[nodiscard]] std::string LyricText(const Condition& condition);

/// A number without trailing zeros, at most 15 significant digits.
[[nodiscard]] std::string NumberText(double value);

}  // namespace gufo::models::ace_music_flash

#endif  // GUFO_MODELS_ACE_MUSIC_FLASH_PROTOCOL_HPP_
