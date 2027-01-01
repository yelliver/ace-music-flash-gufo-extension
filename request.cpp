#include "request.hpp"

#include <algorithm>
#include <gufo/ext/options.hpp>
#include <string_view>

namespace gufo::models::ace_music_flash {
namespace {

namespace experimental = ext::experimental;

/// Text that the tokenizer would read as a control token.
bool HoldsMarkers(std::string_view text) {
  return text.find("<|") != std::string_view::npos ||
         text.find("<think>") != std::string_view::npos ||
         text.find("</think>") != std::string_view::npos ||
         text.find("</abc>") != std::string_view::npos;
}

}  // namespace

experimental::AudioGenerationCapabilities Capabilities() {
  experimental::AudioGenerationCapabilities capabilities;
  capabilities.lyrics = experimental::MediaSupport::kOptional;
  capabilities.language = experimental::MediaSupport::kOptional;
  capabilities.score = experimental::MediaSupport::kOptional;
  capabilities.score_formats = {"abc"};
  capabilities.score_output = true;
  capabilities.plan_only = true;
  capabilities.steps = true;
  capabilities.duration = experimental::AudioDurationControl::kMaximum;
  capabilities.max_seconds = kMaxSeconds;
  capabilities.request_options = {
      {.name = "write_score",
       .type = ext::OptionType::kBoolean,
       .commands = {},
       .help = "Write an ABC score before the music (default true)"}};
  return capabilities;
}

bool MapRequest(const experimental::AudioGenerationRequest& request,
                SongRequest* song, int* steps, std::string* field,
                std::string* error) {
  const auto fail = [&](const char* name, const char* message) {
    if (field != nullptr)
      *field = name;
    if (error != nullptr)
      *error = message;
    return false;
  };
  if (request.prompt.find_first_not_of(" \t\r\n") == std::string::npos)
    return fail("prompt", "prompt must describe the music");
  if (HoldsMarkers(request.prompt))
    return fail("prompt", "prompt must not contain model markers");
  if (HoldsMarkers(request.lyrics))
    return fail("lyrics", "lyrics must not contain model markers");
  // The headings take 21 characters.
  if (CharacterCount(request.prompt) + CharacterCount(request.lyrics) + 32 >
      kMaxPromptCharacters)
    return fail("lyrics",
                "prompt and lyrics must fit 4064 characters together");
  if (request.language &&
      (request.language->size() < 2 || request.language->size() > 3 ||
       !std::ranges::all_of(*request.language,
                            [](char c) { return c >= 'a' && c <= 'z'; })))
    return fail("language", "language must be a code such as vi or en");
  if (!request.score.empty()) {
    if (request.score_format != "abc")
      return fail("score_format", "only ABC scores are supported");
    if (HoldsMarkers(request.score))
      return fail("score", "score must not contain model markers");
    if (CompleteScore(request.score + "\n").empty())
      return fail("score", "score needs a K: line and a complete bar");
  }
  if (request.duration_seconds &&
      (*request.duration_seconds < 1.0 ||
       *request.duration_seconds > kMaxSeconds))
    return fail("duration", "duration must be from 1 to 600 seconds");
  *steps = request.steps.value_or(kDefaultSteps);
  if (*steps < 1 || *steps > 100)
    return fail("steps", "steps must be from 1 to 100");

  *song = {};
  if (const bool* write = ext::FindOption<bool>(request.options, "write_score"))
    song->write_score = *write;
  if (request.plan_only && !song->write_score && request.score.empty())
    return fail("plan_only", "plan_only needs gufo.write_score");
  song->caption = request.prompt;
  song->lyrics = request.lyrics;
  song->language = request.language.value_or("");
  song->score = request.score;
  song->seconds = request.duration_seconds;
  song->plan_only = request.plan_only;
  song->seed = request.seed.value_or(0);
  return true;
}

}  // namespace gufo::models::ace_music_flash
