// The word splitter is adapted from gufo's YuE2 tokenizer (MIT, see
// THIRD_PARTY_NOTICES.md).
#include "tokenizer.hpp"

#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/stringpiece.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gufo::models::ace_music_flash {
namespace {

/// The language model's file: a combining mark is no part of a word.
constexpr std::string_view kLetterWords =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|)"
    R"( ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
/// The acoustic model's file: it is.
constexpr std::string_view kMarkWords =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|)"
    R"( ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

enum class Kind : std::uint8_t { kLetter, kNumber, kNewline, kSpace, kOther };

struct CodePoint {
  std::size_t offset;
  UChar32 value;
  Kind kind;
};

Kind Classify(UChar32 value, bool marks_in_words) {
  if (value == '\r' || value == '\n')
    return Kind::kNewline;
  // `\s` is the Unicode White_Space property.
  if (u_hasBinaryProperty(value, UCHAR_WHITE_SPACE))
    return Kind::kSpace;
  const auto mask = U_GET_GC_MASK(value);
  if ((mask & U_GC_L_MASK) != 0 ||
      (marks_in_words && (mask & U_GC_M_MASK) != 0))
    return Kind::kLetter;
  if ((mask & U_GC_N_MASK) != 0)
    return Kind::kNumber;
  return Kind::kOther;
}

bool IsSpace(Kind kind) {
  return kind == Kind::kSpace || kind == Kind::kNewline;
}

std::vector<CodePoint> CodePoints(std::string_view text, bool marks_in_words) {
  std::vector<CodePoint> points;
  points.reserve(text.size());
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
  const auto length = static_cast<std::int32_t>(text.size());
  for (std::int32_t index = 0; index < length;) {
    const std::int32_t start = index;
    UChar32 value = 0;
    U8_NEXT(bytes, index, length, value);
    if (value < 0)
      value = 0xFFFD;
    points.push_back({static_cast<std::size_t>(start), value,
                      Classify(value, marks_in_words)});
  }
  return points;
}

// `(?i:s)` also matches U+017F under Unicode simple case folding.
bool FoldsTo(UChar32 value, char ascii) {
  return value == ascii || value == ascii - 'a' + 'A' ||
         (ascii == 's' && value == 0x017F);
}

std::size_t ContractionEnd(const std::vector<CodePoint>& points,
                           std::size_t i) {
  if (points[i].value != '\'' || i + 1 >= points.size())
    return 0;
  const UChar32 first = points[i + 1].value;
  for (const char single : {'s', 't', 'm', 'd'}) {
    if (FoldsTo(first, single))
      return i + 2;
  }
  if (i + 2 >= points.size())
    return 0;
  const UChar32 second = points[i + 2].value;
  for (const auto& [left, right] :
       {std::pair{'r', 'e'}, std::pair{'v', 'e'}, std::pair{'l', 'l'}}) {
    if (FoldsTo(first, left) && FoldsTo(second, right))
      return i + 3;
  }
  return 0;
}

// One match of the pattern at `i`, as an exclusive code point index. With
// marks in words, `Classify` has counted them as letters.
std::size_t WordEnd(const std::vector<CodePoint>& points, std::size_t i) {
  const std::size_t n = points.size();
  if (const std::size_t end = ContractionEnd(points, i); end != 0)
    return end;
  const auto run = [&](std::size_t from, auto predicate) {
    while (from < n && predicate(points[from].kind))
      ++from;
    return from;
  };
  const auto is = [](Kind wanted) {
    return [wanted](Kind kind) { return kind == wanted; };
  };
  // [^\r\n\p{L}\p{N}]?\p{L}+
  if (points[i].kind == Kind::kLetter)
    return run(i, is(Kind::kLetter));
  if ((points[i].kind == Kind::kSpace || points[i].kind == Kind::kOther) &&
      i + 1 < n && points[i + 1].kind == Kind::kLetter)
    return run(i + 1, is(Kind::kLetter));
  // \p{N}
  if (points[i].kind == Kind::kNumber)
    return i + 1;
  // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
  std::size_t start = i;
  if (points[i].value == ' ' && i + 1 < n && points[i + 1].kind == Kind::kOther)
    start = i + 1;
  if (points[start].kind == Kind::kOther)
    return run(run(start, is(Kind::kOther)), is(Kind::kNewline));
  // Only whitespace remains.
  const std::size_t space_end = run(i, IsSpace);
  // \s*[\r\n]+: backtracking ends right after the run's last newline.
  for (std::size_t k = space_end; k > i; --k) {
    if (points[k - 1].kind == Kind::kNewline)
      return k;
  }
  // \s+(?!\S), then \s+.
  if (space_end == n || space_end - i < 2)
    return space_end;
  return space_end - 1;
}

/// GPT-2's printable spelling of each byte, UTF-8 encoded.
std::array<std::string, 256> ByteSpellings() {
  std::array<std::string, 256> spellings;
  unsigned next = 256;
  for (unsigned byte = 0; byte < 256; ++byte) {
    const bool printable = (byte >= 0x21 && byte <= 0x7E) ||
                           (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
    const unsigned value = printable ? byte : next++;
    if (value < 0x80) {
      spellings[byte] = std::string(1, static_cast<char>(value));
    } else {
      spellings[byte] = {static_cast<char>(0xC0U | (value >> 6U)),
                         static_cast<char>(0x80U | (value & 0x3FU))};
    }
  }
  return spellings;
}

std::uint64_t PairKey(std::uint32_t left, std::uint32_t right) {
  return (std::uint64_t{left} << 32U) | right;
}

/// The regular expression of the first pre-tokenizer.
std::string SplitPattern(const json::Value& root) {
  const json::Value* pre = root.find("pre_tokenizer");
  const json::Value* steps =
      pre != nullptr ? pre->find("pretokenizers") : nullptr;
  if (steps == nullptr || !steps->is_array() || steps->empty())
    return {};
  const json::Value* pattern = steps->items().front().find("pattern");
  return pattern != nullptr ? pattern->member_str("Regex") : std::string();
}

bool Flag(const json::Value& object, const std::string& name) {
  const json::Value* flag = object.find(name);
  return flag != nullptr && flag->as_bool();
}

std::string Normalize(std::string_view text) {
  UErrorCode status = U_ZERO_ERROR;
  const icu::Normalizer2* nfc = icu::Normalizer2::getNFCInstance(status);
  std::string result;
  icu::StringByteSink<std::string> sink(&result);
  if (U_SUCCESS(status))
    nfc->normalizeUTF8(
        0,
        icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())),
        sink, nullptr, status);
  if (U_FAILURE(status))
    throw std::runtime_error("cannot normalize the text");
  return result;
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& path) {
  const auto fail = [&](const std::string& message) {
    throw std::runtime_error(path.string() + ": " + message);
  };
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  const json::Value root = json::parse(text);
  const json::Value* normalizer = root.find("normalizer");
  const json::Value* model = root.find("model");
  const json::Value* vocabulary =
      model != nullptr ? model->find("vocab") : nullptr;
  const json::Value* merges =
      model != nullptr ? model->find("merges") : nullptr;
  const json::Value* added = root.find("added_tokens");
  const std::string pattern = SplitPattern(root);
  marks_in_words_ = pattern == kMarkWords;
  if (normalizer == nullptr || normalizer->member_str("type") != "NFC" ||
      vocabulary == nullptr || !vocabulary->is_object() || merges == nullptr ||
      !merges->is_array() || added == nullptr || !added->is_array() ||
      model->member_str("type") != "BPE" || Flag(*model, "ignore_merges") ||
      (!marks_in_words_ && pattern != kLetterWords))
    fail("not a released ACE Music tokenizer");

  const std::size_t count = vocabulary->size() + added->size();
  bytes_.resize(count);
  // No id is this large, so it marks a missing token.
  const auto none = static_cast<std::uint32_t>(count);
  const std::array<std::string, 256> spellings = ByteSpellings();
  std::unordered_map<std::string, char> spelled;
  for (std::size_t byte = 0; byte < spellings.size(); ++byte)
    spelled.emplace(spellings[byte], static_cast<char>(byte));
  std::unordered_map<std::string, std::uint32_t> ids;
  ids.reserve(vocabulary->size());
  for (const auto& [spelling, id] : vocabulary->members()) {
    const std::size_t value = id.as_size(count);
    if (value >= count)
      fail("a token id is outside the vocabulary");
    ids.emplace(spelling, static_cast<std::uint32_t>(value));
    // A spelling is made of one- and two-byte characters.
    for (std::size_t i = 0; i < spelling.size();) {
      const std::size_t size =
          static_cast<unsigned char>(spelling[i]) < 0x80 ? 1 : 2;
      const auto byte = spelled.find(spelling.substr(i, size));
      if (byte == spelled.end())
        fail("a token is not spelled in bytes");
      bytes_[value] += byte->second;
      i += size;
    }
  }
  const auto find = [&](const std::string& spelling) {
    const auto found = ids.find(spelling);
    return found == ids.end() ? none : found->second;
  };
  for (std::size_t byte = 0; byte < spellings.size(); ++byte) {
    byte_tokens_[byte] = find(spellings[byte]);
    if (byte_tokens_[byte] == none)
      fail("the vocabulary misses a byte");
  }

  // Two spellings of a merge: "a b" and ["a", "b"].
  merges_.reserve(merges->size());
  std::uint32_t rank = 0;
  for (const json::Value& merge : merges->items()) {
    std::string left;
    std::string right;
    if (merge.is_array() && merge.size() == 2) {
      left = merge.items()[0].str();
      right = merge.items()[1].str();
    } else if (merge.is_string()) {
      const std::string& pair = merge.str();
      const std::size_t space = pair.find(' ');
      if (space == std::string::npos)
        fail("malformed merge");
      left = pair.substr(0, space);
      right = pair.substr(space + 1);
    } else {
      fail("malformed merge");
    }
    const std::uint32_t left_id = find(left);
    const std::uint32_t right_id = find(right);
    const std::uint32_t merged = find(left + right);
    if (left_id == none || right_id == none || merged == none)
      fail("a merge names an unknown token");
    merges_.emplace(PairKey(left_id, right_id), Merge{rank++, merged});
  }

  for (const json::Value& token : added->items()) {
    const std::string content = token.member_str("content");
    const std::size_t id = token.member_size("id", count);
    if (content.empty() || id >= count || Flag(token, "single_word") ||
        Flag(token, "lstrip") || Flag(token, "rstrip") ||
        Flag(token, "normalized"))
      fail("unsupported added token " + content);
    added_.emplace(content, static_cast<std::uint32_t>(id));
    if (content.front() != '<')
      fail("unsupported added token " + content);
    longest_added_ = std::max(longest_added_, content.size());
    bytes_[id] = content;
  }
}

void Tokenizer::EncodeWord(std::string_view word,
                           std::vector<std::uint32_t>* output) const {
  constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
  // `next` is the merge of a symbol with the one after it.
  struct Symbol {
    std::uint32_t token;
    Merge next;
  };
  std::vector<Symbol> symbols;
  symbols.reserve(word.size());
  for (const char byte : word)
    symbols.push_back(
        {byte_tokens_[static_cast<unsigned char>(byte)], {kNone, 0}});
  const auto refresh = [&](std::size_t i) {
    symbols[i].next = {kNone, 0};
    if (i + 1 >= symbols.size())
      return;
    const auto found =
        merges_.find(PairKey(symbols[i].token, symbols[i + 1].token));
    if (found != merges_.end())
      symbols[i].next = found->second;
  };
  for (std::size_t i = 0; i < symbols.size(); ++i)
    refresh(i);
  // The lowest rank first, leftmost on ties, until no pair merges.
  while (true) {
    const auto best = std::ranges::min_element(
        symbols, {}, [](const Symbol& symbol) { return symbol.next.rank; });
    if (best == symbols.end() || best->next.rank == kNone)
      break;
    const auto index = static_cast<std::size_t>(best - symbols.begin());
    best->token = best->next.token;
    symbols.erase(best + 1);
    refresh(index);
    if (index > 0)
      refresh(index - 1);
  }
  for (const Symbol& symbol : symbols)
    output->push_back(symbol.token);
}

void Tokenizer::EncodeText(std::string_view text,
                           std::vector<std::uint32_t>* output) const {
  const std::string normalized = Normalize(text);
  const std::string_view view = normalized;
  const std::vector<CodePoint> points = CodePoints(view, marks_in_words_);
  for (std::size_t i = 0; i < points.size();) {
    const std::size_t end = WordEnd(points, i);
    const std::size_t begin_byte = points[i].offset;
    const std::size_t end_byte =
        end < points.size() ? points[end].offset : view.size();
    EncodeWord(view.substr(begin_byte, end_byte - begin_byte), output);
    i = end;
  }
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(text.size() / 3 + 1);
  std::size_t begin = 0;
  for (std::size_t i = 0; i < text.size();) {
    // Every added token starts with '<'; the longest match wins.
    auto match = added_.end();
    if (text[i] == '<') {
      for (std::size_t size = std::min(longest_added_, text.size() - i);
           size > 0 && match == added_.end(); --size)
        match = added_.find(text.substr(i, size));
    }
    if (match == added_.end()) {
      ++i;
      continue;
    }
    EncodeText(text.substr(begin, i - begin), &ids);
    ids.push_back(match->second);
    i += match->first.size();
    begin = i;
  }
  EncodeText(text.substr(begin), &ids);
  return ids;
}

std::string Tokenizer::Decode(std::span<const std::uint32_t> ids) const {
  std::string text;
  for (const std::uint32_t id : ids) {
    if (id < bytes_.size())
      text += bytes_[id];
  }
  return text;
}

TokenIds Tokenizer::StageIds() const {
  const auto single = [&](std::string_view text) {
    const auto found = added_.find(text);
    if (found == added_.end())
      throw std::runtime_error("the tokenizer has no token " +
                               std::string(text));
    return found->second;
  };
  const TokenIds ids{single("<|endoftext|>"), single("<|im_end|>"),
                     single("</think>"), single("<|00000|>")};
  if (single("<|32767|>") != ids.music + kMusicTokens - 1 ||
      ids.text_end >= ids.turn_end || ids.turn_end >= ids.music)
    throw std::runtime_error("the tokenizer's music tokens are out of order");
  return ids;
}

}  // namespace gufo::models::ace_music_flash
