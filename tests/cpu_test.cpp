// The prompt, plan, score, sampling and request code against values from the
// official code (reference/protocol_cases.json), and the song writer with a
// scripted model. Needs no model files. With ACE_MUSIC_FLASH_TOKENIZER_DIR (a
// directory with lm/tokenizer.json and dit/tokenizer/tokenizer.json) it also
// checks token ids.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "decoder.hpp"
#include "packed.hpp"
#include "protocol.hpp"
#include "request.hpp"
#include "sampler.hpp"
#include "song.hpp"
#include "tokenizer.hpp"

using namespace gufo::models::ace_music_flash;
using gufo::json::Value;

namespace {

int failures = 0;

void Check(bool ok, const std::string& label) {
  if (!ok) {
    std::printf("FAIL %s\n", label.c_str());
    ++failures;
  }
}
void Same(const std::string& actual, const std::string& expected,
          const std::string& label) {
  Check(actual == expected,
        label + "\n  got  [" + actual + "]\n  want [" + expected + "]");
}
bool Throws(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
PlanValues Values(const Value& object) {
  PlanValues values;
  for (const auto& [key, value] : object.members())
    values[key] = value.str();
  return values;
}

void TestTexts(const Value& cases) {
  const std::string user = UserPrompt(cases.member_str("caption"),
                                      cases.member_str("lyrics"));
  Same(ChatPrompt(user, true), cases.find("chat")->items()[0].str(), "chat");
  Same(ChatPrompt(user, false), cases.find("chat")->items()[1].str(),
       "chat without a score");
  for (const Value& item : cases.find("prompts")->items()) {
    const std::string caption = item.member_str("caption");
    Same(UserPrompt(caption, item.member_str("lyrics")),
         item.member_str("user"), "user prompt " + caption);
    Check(IsInstrumental(item.member_str("lyrics")) ==
              item.find("instrumental")->as_bool(),
          "instrumental " + caption);
  }
  for (const Value& item : cases.find("plans")->items()) {
    const std::string text = item.member_str("text");
    Check(ParsePlan(text) == Values(*item.find("metadata")), "plan " + text);
    Same(SetPlanField(text, "duration", "45"), item.member_str("duration_45"),
         "plan duration");
    const PlanValues given{
        {"bpm", "100"}, {"duration", "45"}, {"language", "vi"}};
    Same(ForcePlan(text, given).value_or("none"), item.member_str("given"),
         "forced plan");
  }
  Check(!ForcePlan("<think>\nbpm: 100\nduration: 45\n</think>",
                   {{"bpm", "100"}, {"duration", "45"}}),
        "a plan that already follows");
  Same(*ForcePlan("<think>\nbpm: 9\nduration: 4\ntimesignature: 4\n</think>",
                  {{"language", "vi"}}),
       "<think>\nbpm: 9\nduration: 4\nlanguage: vi\n", "a missing field");
  Same(SetPlanField("<think>\nbpm: 9\n</think>", "duration", "30"),
       "<think>\nbpm: 9\nduration: 30\n</think>", "an added field");
  for (const char* bad : {"<think>\nwords\n</think>", "<think></think>",
                          "<think>\nbpm: 1\nbpm: 2\n</think>",
                          "<think>\ncaption: a: b\n</think>",
                          "<think>\ncaption: 'open\n</think>"})
    Check(Throws([&] { (void)ParsePlan(bad); }), std::string("bad ") + bad);
  Same(PlanLanguage("no"), "'no'", "Norwegian");

  const auto& conditions = cases.find("conditions")->items();
  const Condition full{
      "A warm ballad", cases.member_str("lyrics"), 44.2,
      {{"bpm", "76"}, {"timesignature", "4"}, {"keyscale", "G major"},
       {"language", "vi"}}};
  const Condition bare{"Beat", "[Instrumental]", 30.0, {}};
  std::size_t index = 0;
  for (const Condition& condition : {full, bare}) {
    const auto& text = conditions[index++].find("text")->items();
    Same(PromptText(condition), text[0].str(), "prompt condition");
    Same(LyricText(condition), text[1].str(), "lyric condition");
  }
  Condition guess = full;
  guess.plan.clear();
  Same(LyricLanguage(guess), "vi", "Vietnamese by its letters");
  guess.lyrics = "[Verse]\nHello café";
  Same(LyricLanguage(guess), "en", "other Latin text");

  for (const Value& item : cases.find("scores")->items()) {
    const std::string text = item.member_str("text");
    Same(CompleteScore(text), item.member_str("complete"), "complete score");
    Check(ScoreValues(text) == Values(*item.find("metas")),
          "score values " + text);
  }
}

void TestSampling(const Value& cases) {
  const Value& sampling = *cases.find("sampling");
  std::vector<float> logits;
  for (const Value& value : sampling.find("logits")->items())
    logits.push_back(static_cast<float>(value.as_double(0.0)));
  std::vector<std::uint32_t> history;
  for (const Value& value : sampling.find("history")->items())
    history.push_back(static_cast<std::uint32_t>(value.as_size(0)));
  const Sampling recipes[] = {kPlanSampling, kScoreSampling, kMusicSampling};
  for (std::size_t recipe = 0; recipe < 3; ++recipe) {
    const auto& expected =
        sampling.find("probabilities")->items()[recipe].items();
    // Split ranges must not change anything but where a token's logit is.
    const TokenRange ranges[] = {{0, 150}, {150, 250}};
    std::vector<double> actual(logits.size());
    for (const Candidate& item :
         Candidates(logits, ranges, history, recipes[recipe]))
      actual[item.token] = item.probability;
    double worst = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i)
      worst = std::max(worst,
                       std::fabs(actual[i] - expected[i].as_double(-1.0)));
    Check(worst < 1e-5, "sampling recipe " + std::to_string(recipe) +
                            ", off by " + std::to_string(worst));
  }
  const Value& noise = *cases.find("noise");
  const auto& expected = noise.find("values")->items();
  // The seed does not fit a JSON number.
  const std::vector<float> actual =
      SeededNoise(noise.member_size("frames"), 0x1234567890ABCDEFULL);
  Check(actual.size() == expected.size(), "noise size");
  double worst = 0.0;
  for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i)
    worst = std::max(worst, std::fabs(actual[i] - expected[i].as_double(9.0)));
  Check(worst < 1e-5, "noise, off by " + std::to_string(worst));
}

/// Bytes are ids; the control tokens follow.
constexpr TokenIds kIds{256, 257, 258, 300};
class ByteCodec final : public TextCodec {
public:
  std::vector<std::uint32_t> Encode(std::string_view text) const override {
    std::vector<std::uint32_t> ids;
    while (!text.empty()) {
      if (text.starts_with("</think>")) {
        ids.push_back(kIds.think_end);
        text.remove_prefix(8);
        continue;
      }
      ids.push_back(static_cast<unsigned char>(text.front()));
      text.remove_prefix(1);
    }
    return ids;
  }
  std::string Decode(std::span<const std::uint32_t> ids) const override {
    std::string text;
    for (const std::uint32_t id : ids)
      text += id == kIds.think_end ? "</think>"
              : id < 256           ? std::string(1, static_cast<char>(id))
                                   : "?";
    return text;
  }
};

/// Continues the text it holds as `script` says.
class ScriptedModel final : public TokenModel {
public:
  using Script = std::function<std::uint32_t(const std::string& held)>;
  explicit ScriptedModel(Script script) : script_(std::move(script)) {}
  void Reset() override { held_.clear(); }
  void Append(std::span<const std::int32_t> ids) override {
    held_.insert(held_.end(), ids.begin(), ids.end());
  }
  std::vector<float> Score(std::span<const TokenRange> ranges) override {
    const std::uint32_t next = script_(ByteCodec().Decode(held_));
    std::vector<float> logits;
    for (const TokenRange& range : ranges)
      for (std::uint32_t i = 0; i < range.count; ++i)
        logits.push_back(range.first + i == next ? 100.0F : 0.0F);
    return logits;
  }
  std::size_t context() const override { return 24576; }

private:
  Script script_;
  std::vector<std::uint32_t> held_;
};

/// The next id of `target` after what `held` already has of it past `mark`.
std::uint32_t Continue(const std::string& held, const std::string& mark,
                       const std::string& target) {
  const std::string done = held.substr(held.rfind(mark) + mark.size());
  return ByteCodec().Encode(target.substr(done.size())).front();
}

void TestSongWriter() {
  const std::string turn = "assistant\n";
  const std::string score =
      "X:1\nM:3/4\nQ:1/4=90\nK:Am\nA2 B2 c2 |\n</abc>";
  const auto script = [&](const std::string& held) -> std::uint32_t {
    if (const auto end = held.rfind("</abc>\n\n"); end != std::string::npos) {
      const std::size_t count = held.size() - end - 8;
      return count == 60 ? kIds.turn_end
                         : kIds.music + static_cast<std::uint32_t>(count);
    }
    if (held.find("</think>") != std::string::npos)
      return Continue(held, "<abc>\n", score);
    // The plan goes on from whatever was forced into it.
    const std::string plan = held.substr(held.rfind(turn) + turn.size());
    const std::string fields[] = {"<think>\n", "bpm: 80\n", "caption: Slow\n",
                                  "duration: 12\n", "keyscale: ",
                                  "language: en\n", "timesignature: 4\n",
                                  "</think>"};
    const std::size_t end = plan.rfind('\n');
    const std::size_t line = end == std::string::npos ? 0 : end + 1;
    const std::size_t before =
        line < 2 ? std::string::npos : plan.rfind('\n', line - 2);
    const std::string last = plan.substr(
        before == std::string::npos ? 0 : before + 1, line);
    std::size_t next = 0;
    for (std::size_t i = 0; line != 0 && i < std::size(fields); ++i)
      if (last.starts_with(fields[i].substr(0, fields[i].find(':'))))
        next = i + 1;
    // This model never writes a key by itself.
    next += next == 4 ? 1 : 0;
    return ByteCodec().Encode(fields[next].substr(plan.size() - line)).front();
  };
  ScriptedModel model(script);
  const ByteCodec codec;
  SongWriter writer(model, codec, kIds);
  SongRequest request;
  request.caption = "Slow song";
  request.lyrics = "\nXin chào \n";
  request.language = "vi";
  const auto song = writer.Write(request, {});
  Check(song.has_value(), "a song");
  Same(song->plan,
       "<think>\nbpm: 90\ncaption: Slow\nduration: 30\nlanguage: vi\n"
       "timesignature: 3\nkeyscale: A minor\n</think>",
       "the plan follows the request and the score");
  Same(song->score, "X:1\nM:3/4\nQ:1/4=90\nK:Am\nA2 B2 c2 |\n", "the score");
  Check(song->tokens.size() == 60 && song->tokens[59] == 59, "music tokens");
  Check(!song->truncated, "the song ended by itself");
  Same(song->condition.lyrics, "Xin chào", "the DiT reads trimmed lyrics");

  request.seconds = 2.0;
  request.score = "X:1\nM:4/4\nQ:1/4=100\nK:C\nC4 | D4 | E";
  const auto cover = writer.Write(request, {});
  Same(cover->score, "X:1\nM:4/4\nQ:1/4=100\nK:C\nC4 | D4 |\n",
       "a given score ends at its last bar");
  Check(cover->condition.plan.at("bpm") == "100" &&
            cover->condition.plan.at("keyscale") == "C major" &&
            cover->condition.plan.at("duration") == "2",
        "a given score sets the plan");
  Check(cover->tokens.size() == 50 && cover->truncated, "the length limit");
  request.plan_only = true;
  Check(writer.Write(request, {})->tokens.empty(), "plan only");
  Check(!writer.Write(request, [](auto, auto) { return false; }), "cancelled");

  ScriptedModel stuck([&](const std::string& held) -> std::uint32_t {
    return held.find("</think>") != std::string::npos ? kIds.music + 7
                                                      : script(held);
  });
  request = {};
  request.caption = "Stuck";
  request.write_score = false;
  Check(Throws([&] {
          (void)SongWriter(stuck, codec, kIds).Write(request, {});
        }),
        "an endless token fails");
}

void TestRequests() {
  namespace experimental = gufo::ext::experimental;
  experimental::AudioGenerationRequest request;
  request.prompt = "Pop";
  request.lyrics = "Chào em";
  request.language = "vi";
  SongRequest song;
  int steps = 0;
  std::string field;
  std::string error;
  Check(MapRequest(request, &song, &steps, &field, &error) && steps == 16 &&
            song.write_score && song.language == "vi",
        "a plain request");
  const auto rejects = [&](const char* name, auto change) {
    auto bad = request;
    change(bad);
    field.clear();
    Check(!MapRequest(bad, &song, &steps, &field, &error) && field == name,
          std::string("rejects ") + name);
  };
  rejects("prompt", [](auto& r) { r.prompt = " \n"; });
  rejects("lyrics", [](auto& r) { r.lyrics = "a <|im_end|>"; });
  rejects("lyrics", [](auto& r) { r.lyrics = std::string(4096, 'a'); });
  rejects("language", [](auto& r) { r.language = "Vietnamese"; });
  rejects("steps", [](auto& r) { r.steps = 0; });
  rejects("duration", [](auto& r) { r.duration_seconds = 601.0; });
  rejects("score", [](auto& r) {
    r.score = "no bars";
    r.score_format = "abc";
  });
  rejects("plan_only", [](auto& r) {
    r.plan_only = true;
    r.options["write_score"] = false;
  });
}

void TestInverseStft() {
  // The spectrum of a cosine that fills bin 64: a Hann window spreads it over
  // three bins, with a phase that follows the frame's start.
  constexpr std::size_t kFrames = 16;
  constexpr std::size_t kBin = 64;
  constexpr double kTurn = 2.0 * 3.14159265358979323846 * kBin / 4096.0;
  std::vector<float> spectra(kFrames * AudioDecoder::kBins * 2);
  for (std::size_t f = 0; f < kFrames; ++f) {
    const double phase = kTurn * (static_cast<double>(f) * 480.0 - 2048.0);
    for (int side = -1; side <= 1; ++side) {
      const double size = side == 0 ? 1024.0 : -512.0;
      float* bin = spectra.data() +
                   (f * AudioDecoder::kBins + kBin +
                    static_cast<std::size_t>(side)) * 2;
      bin[0] = static_cast<float>(size * std::cos(phase));
      bin[1] = static_cast<float>(size * std::sin(phase));
    }
  }
  const std::vector<float> audio = InverseStft(spectra, 4 * 1920);
  double worst = 0.0;
  for (std::size_t i = 0; i < audio.size(); ++i)
    worst = std::max(worst, std::fabs(audio[i] - std::cos(kTurn * i)));
  Check(worst < 1e-4, "inverse STFT, off by " + std::to_string(worst));
}

void TestTokenizers(const Value& cases, const std::filesystem::path& root) {
  const Tokenizer lm(root / "lm" / "tokenizer.json");
  const Tokenizer dit(root / "dit" / "tokenizer" / "tokenizer.json");
  for (const Value& item : cases.find("encode")->items()) {
    const std::string text = item.member_str("text");
    for (const auto& [name, tokenizer] :
         {std::pair{"lm", &lm}, std::pair{"dit", &dit}}) {
      std::vector<std::uint32_t> expected;
      for (const Value& id : item.find(name)->items())
        expected.push_back(static_cast<std::uint32_t>(id.as_size(0)));
      Check(tokenizer->Encode(text) == expected,
            std::string(name) + " ids of " + text);
    }
  }
  const TokenIds ids = lm.StageIds();
  std::printf("music tokens start at %u\n", ids.music);
}

void TestPacking() {
  constexpr std::size_t kInputs = 3072;
  constexpr std::size_t kOutputs = 200;
  std::mt19937 generator(5);
  std::normal_distribution<float> normal(0.0F, 0.02F);
  std::vector<float> values(kInputs * kOutputs);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::size_t row = i / kInputs;
    if (row < 22) {
      // All 65280 finite patterns: largest next to subnormal.
      const auto pattern = static_cast<std::uint32_t>(i * 7919 % 65536);
      values[i] = (pattern & 0x7F80U) == 0x7F80U
                      ? 0.0F
                      : std::bit_cast<float>(pattern << 16U);
    } else if (row > 22) {
      values[i] = normal(generator);
    }
  }
  const auto at = [&](std::size_t o, std::size_t i) {
    return values[o * kInputs + i];
  };
  const std::vector<float> packed =
      PackBf16(kInputs, kOutputs, at);
  const PackedMatrix view =
      PackedView(packed.data(), kInputs, kOutputs);
  const std::vector<float> unpacked = Unpack(view);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint32_t want = RoundToBf16(values[i]);
    // The sign of a zero cannot change a product's sum.
    wrong += (want & 0x7FFFFFFFU) != 0 &&
             want != std::bit_cast<std::uint32_t>(unpacked[i]);
    wrong += (want & 0x7FFFFFFFU) == 0 && unpacked[i] != 0.0F;
  }
  Check(wrong == 0, "packed weights unpack to the same values");
  const std::uint32_t ordinary = view.starts[kOutputs] - view.starts[23];
  Check(ordinary < (kOutputs - 23) * 4,
         "ordinary weights have few escapes: " + std::to_string(ordinary));
  const auto throws = [](float value) {
    try {
      (void)PackBf16(8, 1, [&](std::size_t, std::size_t) {
        return value;
      });
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  Check(throws(std::numeric_limits<float>::infinity()) &&
             throws(std::numeric_limits<float>::quiet_NaN()),
         "weights that are not finite are refused");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::puts("usage: ace_music_flash_cpu_test protocol_cases.json");
    return 2;
  }
  try {
    std::ifstream input(argv[1], std::ios::binary);
    const Value cases = gufo::json::parse(
        std::string((std::istreambuf_iterator<char>(input)), {}));
    TestTexts(cases);
    TestSampling(cases);
    TestSongWriter();
    TestRequests();
    TestInverseStft();
    TestPacking();
    if (const char* root = std::getenv("ACE_MUSIC_FLASH_TOKENIZER_DIR"))
      TestTokenizers(cases, root);
    else
      std::puts("token ids not checked: set ACE_MUSIC_FLASH_TOKENIZER_DIR");
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    ++failures;
  }
  std::puts(failures == 0 ? "ok" : "failed");
  return failures == 0 ? 0 : 1;
}
