#include "song.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::size_t kPlanTokens = 1024;
constexpr std::size_t kScoreTokens = 8192;
constexpr int kPlanAttempts = 5;
constexpr std::uint64_t kPlanSeedStride = 1000003;
constexpr std::size_t kRepeatLimit = 16;
constexpr int kRepeatRecoveries = 3;
constexpr std::string_view kScoreEnd = "</abc>";
constexpr std::string_view kPlanEnd = "</think>";
/// Enough tokens to see `kScoreEnd` however it is split.
constexpr std::size_t kTailTokens = 8;

double PlanSeconds(const PlanValues& plan) {
  const auto found = plan.find("duration");
  if (found == plan.end())
    throw std::runtime_error("the plan has no duration");
  std::size_t used = 0;
  double seconds = NAN;
  try {
    seconds = std::stod(found->second, &used);
  } catch (const std::exception&) {
  }
  if (!std::isfinite(seconds) || used != found->second.size())
    throw std::runtime_error("the plan's duration is not a number");
  return seconds;
}

}  // namespace

void SongWriter::Feed(std::span<const std::uint32_t> ids) {
  // The recurrent state cannot step back, so only an extension keeps it.
  std::size_t kept = held_.size();
  if (kept >= ids.size() || !std::equal(held_.begin(), held_.end(), ids.begin())) {
    model_.Reset();
    held_.clear();
    kept = 0;
  }
  const std::vector<std::int32_t> added(
      ids.begin() + static_cast<std::ptrdiff_t>(kept), ids.end());
  model_.Append(added);
  held_.assign(ids.begin(), ids.end());
}

SongWriter::End SongWriter::Sample(const Stage& stage,
                                   const std::vector<std::uint32_t>& prefix,
                                   std::vector<std::uint32_t>& ids,
                                   std::size_t limit, std::uint64_t seed,
                                   const Progress& progress) {
  std::mt19937_64 generator(seed);
  std::vector<std::uint32_t> sequence = prefix;
  sequence.insert(sequence.end(), ids.begin(), ids.end());
  if (sequence.size() >= model_.context())
    throw std::runtime_error("the prompt fills the model's context");
  std::size_t run = 0;
  while (ids.size() < limit && sequence.size() < model_.context()) {
    if (progress && !progress(stage.name, ids.size()))
      return End::kCancelled;
    Feed(sequence);
    const std::uint32_t token =
        Draw(Candidates(model_.Score(stage.ranges), stage.ranges, ids,
                        stage.sampling),
             generator);
    run = !ids.empty() && ids.back() == token ? run + 1 : 1;
    ids.push_back(token);
    sequence.push_back(token);
    if (std::ranges::find(stage.stops, token) != stage.stops.end())
      return End::kStop;
    if (stage.repeat_limit != 0 && run >= stage.repeat_limit) {
      ids.resize(ids.size() - run);
      return End::kRepeat;
    }
    if (!stage.stop_text.empty() &&
        codec_.Decode(std::span(ids).last(std::min(ids.size(), kTailTokens)))
                .find(stage.stop_text) != std::string::npos)
      return End::kStop;
  }
  return End::kLength;
}

bool SongWriter::WritePlan(const SongRequest& request, const std::string& chat,
                           const PlanValues& given, const Progress& progress,
                           Song& song) {
  const std::vector<std::uint32_t> prefix = codec_.Encode(chat);
  Stage stage{.name = "plan",
              .ranges = {{0, ids_.music}},
              .sampling = kPlanSampling,
              .stops = {ids_.text_end, ids_.turn_end, ids_.think_end},
              .stop_text = {},
              .repeat_limit = 0};
  const std::uint32_t after = ids_.music + kMusicTokens;
  if (after < LanguageModel::kVocabulary)
    stage.ranges.push_back(
        {after, static_cast<std::uint32_t>(LanguageModel::kVocabulary) - after});
  for (int attempt = 0;; ++attempt) {
    try {
      std::vector<std::uint32_t> ids;
      // The tempo comes first in a plan, so it is there before the model is.
      if (const auto bpm = given.find("bpm"); bpm != given.end())
        ids = codec_.Encode("<think>\nbpm: " + bpm->second + "\n");
      std::string plan;
      for (std::size_t corrections = 0;; ++corrections) {
        const End end = Sample(
            stage, prefix, ids, kPlanTokens,
            request.seed + static_cast<std::uint64_t>(attempt) * kPlanSeedStride,
            progress);
        if (end == End::kCancelled)
          return false;
        plan = codec_.Decode(ids);
        const std::size_t close = plan.find(kPlanEnd);
        if (close == std::string::npos)
          throw std::runtime_error("the model did not close its plan");
        plan.resize(close + kPlanEnd.size());
        const auto forced = ForcePlan(plan, given);
        if (!forced)
          break;
        if (corrections >= given.size())
          throw std::runtime_error("the model dropped the requested fields");
        ids = codec_.Encode(*forced);
      }
      PlanValues values = ParsePlan(plan);
      const double planned = PlanSeconds(values);
      const double seconds =
          request.seconds
              ? *request.seconds
              : std::clamp(planned, kMinAutomaticSeconds, kMaxSeconds);
      if (seconds != planned) {
        plan = SetPlanField(plan, "duration", NumberText(seconds));
        values = ParsePlan(plan);
      }
      song.plan = plan;
      const auto caption = values.find("caption");
      song.condition = {
          caption != values.end() ? caption->second : TrimSpace(request.caption),
          TrimSpace(request.lyrics), seconds, values};
      return true;
    } catch (const std::runtime_error&) {
      if (attempt + 1 >= kPlanAttempts)
        throw;
    }
  }
}

bool SongWriter::WriteScore(const SongRequest& request, const std::string& chat,
                            const PlanValues& given, const Progress& progress,
                            Song& song) {
  const Stage stage{.name = "score",
                    .ranges = {{0, ids_.text_end}},
                    .sampling = kScoreSampling,
                    .stops = {},
                    .stop_text = kScoreEnd,
                    .repeat_limit = 0};
  std::vector<std::uint32_t> ids;
  if (Sample(stage, codec_.Encode(chat + song.plan + "\n<abc>\n"), ids,
             kScoreTokens, request.seed, progress) == End::kCancelled)
    return false;
  song.score = codec_.Decode(ids);
  if (const std::size_t close = song.score.find(kScoreEnd);
      close != std::string::npos) {
    song.score.resize(close);
  } else {
    song.truncated = true;
    song.score = CompleteScore(song.score);
    if (song.score.empty())
      return true;
    song.score += '\n';
  }
  // The music follows the score, so where the model's plan disagrees with the
  // score's own header, the header wins.
  for (const auto& [key, value] : ScoreValues(song.score)) {
    const auto planned = song.condition.plan.find(key);
    if (given.contains(key) ||
        (planned != song.condition.plan.end() && planned->second == value))
      continue;
    song.plan = SetPlanField(song.plan, key, value);
    song.condition.plan[key] = value;
  }
  return true;
}

bool SongWriter::WriteMusic(const SongRequest& request,
                            const std::string& prompt, const Progress& progress,
                            Song& song) {
  const Stage stage{.name = "music",
                    .ranges = {{ids_.text_end, 1},
                               {ids_.turn_end, 1},
                               {ids_.music, kMusicTokens}},
                    .sampling = kMusicSampling,
                    .stops = {ids_.text_end, ids_.turn_end},
                    .stop_text = {},
                    .repeat_limit = kRepeatLimit};
  const auto limit = static_cast<std::size_t>(
      std::floor(request.seconds.value_or(kMaxSeconds) * kTokensPerSecond));
  const std::vector<std::uint32_t> prefix = codec_.Encode(prompt);
  std::vector<std::uint32_t> ids;
  End end = End::kRepeat;
  for (int recovery = 0; end == End::kRepeat; ++recovery) {
    if (recovery > kRepeatRecoveries)
      throw std::runtime_error(
          "the language model kept repeating one music token");
    end = Sample(stage, prefix, ids, limit,
                 request.seed + 1 + static_cast<std::uint64_t>(recovery),
                 progress);
  }
  if (end == End::kCancelled)
    return false;
  song.truncated = song.truncated || end == End::kLength;
  for (const std::uint32_t id : ids)
    if (id >= ids_.music && id - ids_.music < kMusicTokens)
      song.tokens.push_back(static_cast<std::int32_t>(id - ids_.music));
  if (song.tokens.empty())
    throw std::runtime_error("the language model wrote no music");
  return true;
}

std::optional<Song> SongWriter::Write(const SongRequest& request,
                                      const Progress& progress) {
  Song song;
  const bool with_score = request.write_score || !request.score.empty();
  const std::string user = UserPrompt(request.caption, request.lyrics);
  const std::string chat = ChatPrompt(user, with_score);
  PlanValues given;
  std::string supplied;
  if (!request.score.empty()) {
    supplied = CompleteScore(request.score + "\n");
    if (supplied.empty())
      throw std::runtime_error(
          "the score needs a K: line and at least one complete bar");
    given = ScoreValues(supplied);
  }
  if (!request.language.empty())
    given["language"] = PlanLanguage(request.language);
  if (request.seconds)
    given["duration"] = NumberText(*request.seconds);

  held_.clear();
  model_.Reset();
  if (!WritePlan(request, chat, given, progress, song))
    return std::nullopt;
  if (!supplied.empty())
    song.score = supplied + "\n";
  else if (with_score && !WriteScore(request, chat, given, progress, song))
    return std::nullopt;
  if (request.plan_only) {
    if (song.score.empty())
      throw std::runtime_error("the model wrote no complete bar");
    return song;
  }
  // Without a usable score, the prompt must not promise one.
  const std::string prompt =
      song.score.empty()
          ? ChatPrompt(user, false) + song.plan + "\n\n"
          : chat + song.plan + "\n<abc>\n" + song.score + "</abc>\n\n";
  if (!WriteMusic(request, prompt, progress, song))
    return std::nullopt;
  return song;
}

}  // namespace gufo::models::ace_music_flash
