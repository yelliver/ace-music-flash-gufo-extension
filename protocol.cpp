#include "protocol.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace gufo::models::ace_music_flash {
namespace {

constexpr std::string_view kThink = "<think>";
constexpr std::string_view kThinkEnd = "</think>";

/// Decodes the character at `at` and moves past it; a stray byte counts as
/// one character.
char32_t NextCharacter(std::string_view text, std::size_t& at) {
  const auto lead = static_cast<unsigned char>(text[at++]);
  const std::size_t more = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0;
  if (more == 0 || at + more > text.size())
    return lead;
  char32_t value = lead & (0x3FU >> more);
  for (std::size_t i = 0; i < more; ++i)
    value = (value << 6U) | (static_cast<unsigned char>(text[at + i]) & 0x3FU);
  at += more;
  return value;
}

void AppendUtf8(std::string& text, char32_t c) {
  if (c < 0x80) {
    text += static_cast<char>(c);
    return;
  }
  const int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
  constexpr unsigned kLead[] = {0, 0xC0, 0xE0, 0xF0};
  text += static_cast<char>(kLead[more] | (c >> (6 * more)));
  for (int i = more - 1; i >= 0; --i)
    text += static_cast<char>(0x80U | ((c >> (6 * i)) & 0x3FU));
}

/// Python's str.isspace.
bool IsSpace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 ||
         c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}
/// Byte order and direction marks that pasted lyrics carry.
bool IsMark(char32_t c) {
  return c == 0xFEFF || (c >= 0x200B && c <= 0x200F) || c == 0x061C ||
         (c >= 0x202A && c <= 0x202E) || (c >= 0x2066 && c <= 0x2069);
}
/// Where Python's str.splitlines breaks.
bool IsLineBreak(char32_t c) {
  return (c >= 0x0A && c <= 0x0D) || (c >= 0x1C && c <= 0x1E) || c == 0x85 ||
         c == 0x2028 || c == 0x2029;
}

template<typename Predicate>
std::string_view Strip(std::string_view text, Predicate drop) {
  std::size_t begin = text.size();
  std::size_t end = 0;
  for (std::size_t at = 0; at < text.size();) {
    const std::size_t start = at;
    if (!drop(NextCharacter(text, at))) {
      begin = std::min(begin, start);
      end = at;
    }
  }
  return begin < end ? text.substr(begin, end - begin) : std::string_view();
}

std::string_view StripSpace(std::string_view text) {
  return Strip(text, IsSpace);
}

std::vector<std::string_view> SplitLines(std::string_view text) {
  std::vector<std::string_view> lines;
  std::size_t begin = 0;
  for (std::size_t at = 0; at < text.size();) {
    const std::size_t start = at;
    if (!IsLineBreak(NextCharacter(text, at)))
      continue;
    lines.push_back(text.substr(begin, start - begin));
    if (text[start] == '\r' && at < text.size() && text[at] == '\n')
      ++at;
    begin = at;
  }
  if (begin < text.size())
    lines.push_back(text.substr(begin));
  return lines;
}

std::string_view DropByteOrderMark(std::string_view text) {
  while (text.starts_with("\xEF\xBB\xBF"))
    text.remove_prefix(3);
  return text;
}

/// Only `[...]` groups, none empty.
bool IsTagLine(std::string_view line) {
  while (!line.empty()) {
    const std::size_t end = line.find(']');
    if (line.front() != '[' || end == std::string_view::npos || end < 2)
      return false;
    line = StripSpace(line.substr(end + 1));
  }
  return true;
}

bool IsLetter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool IsDigit(char c) { return c >= '0' && c <= '9'; }

[[noreturn]] void BadPlan(const std::string& reason) {
  throw std::runtime_error("the plan is not readable: " + reason);
}

struct Field {
  std::string_view key;
  /// The value as written, within the plan, without its line break.
  std::size_t begin;
  std::size_t value_begin;
  std::size_t end;
};

struct PlanSpan {
  std::size_t begin;
  std::size_t end;
};

PlanSpan Body(std::string_view plan) {
  const std::size_t start = plan.find(kThink);
  const std::size_t begin =
      start == std::string_view::npos ? 0 : start + kThink.size();
  const std::size_t end = plan.find(kThinkEnd, begin);
  return {begin, end == std::string_view::npos ? plan.size() : end};
}

/// Splits the body at its unindented `key:` lines.
std::vector<Field> Fields(std::string_view plan) {
  const PlanSpan body = Body(plan);
  std::vector<Field> fields;
  for (std::size_t line = body.begin; line < body.end;) {
    std::size_t next = plan.find('\n', line);
    next = std::min(next == std::string_view::npos ? body.end : next + 1,
                    body.end);
    const std::string_view text = plan.substr(line, next - line);
    const std::size_t content_end = line + StripSpace(text).size() +
                                    (text.find_first_not_of(" \t\r\n") ==
                                             std::string_view::npos
                                         ? 0
                                         : text.find_first_not_of(" \t\r\n"));
    if (StripSpace(text).empty()) {
      line = next;
      continue;
    }
    if (text.front() == ' ' || text.front() == '\t') {
      if (fields.empty())
        BadPlan("it starts with an indented line");
      fields.back().end = content_end;
    } else {
      const std::size_t colon = text.find(':');
      if (colon == std::string_view::npos || colon == 0 ||
          !std::ranges::all_of(text.substr(0, colon), [](char c) {
            return IsLetter(c) || IsDigit(c) || c == '_';
          }))
        BadPlan("a line is no field");
      for (const Field& field : fields)
        if (field.key == text.substr(0, colon))
          BadPlan("a field repeats");
      fields.push_back(
          {text.substr(0, colon), line, line + colon + 1, content_end});
    }
    line = next;
  }
  if (fields.empty())
    BadPlan("it has no fields");
  return fields;
}

std::string DoubleQuoted(std::string_view text) {
  std::string value;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\') {
      value += text[i];
      continue;
    }
    if (++i == text.size())
      BadPlan("an escape is cut off");
    const std::size_t digits = text[i] == 'x'   ? 2
                               : text[i] == 'u' ? 4
                               : text[i] == 'U' ? 8
                                                : 0;
    if (digits != 0) {
      std::uint32_t code = 0;
      const char* first = text.data() + i + 1;
      if (i + digits >= text.size() ||
          std::from_chars(first, first + digits, code, 16).ptr !=
              first + digits)
        BadPlan("an escape is not hexadecimal");
      AppendUtf8(value, code);
      i += digits;
      continue;
    }
    switch (text[i]) {
      case 'n': value += '\n'; break;
      case 't': value += '\t'; break;
      case 'r': value += '\r'; break;
      case '_': AppendUtf8(value, 0xA0); break;
      case 'N': AppendUtf8(value, 0x85); break;
      case ' ':
      case '"':
      case '/':
      case '\\': value += text[i]; break;
      default: BadPlan("an escape is unknown");
    }
  }
  return value;
}

/// Joins wrapped lines as YAML folds them: one break is a space, more are one
/// fewer line breaks. In double quotes a final backslash joins without one.
std::string Fold(std::string_view text, bool escapes) {
  std::string value;
  std::size_t breaks = 0;
  bool joined = false;
  for (std::size_t line = 0; line <= text.size();) {
    std::size_t end = text.find('\n', line);
    if (end == std::string_view::npos)
      end = text.size();
    std::string_view part = text.substr(line, end - line);
    const bool first = line == 0;
    const bool last = end == text.size();
    if (!first)
      part.remove_prefix(
          std::min(part.find_first_not_of(" \t"), part.size()));
    if (!last)
      part = part.substr(0, part.find_last_not_of(" \t\r") + 1);
    line = end + 1;
    if (part.empty() && !first && !last) {
      ++breaks;
      continue;
    }
    if (!first && !joined)
      value += breaks == 0 ? std::string(1, ' ') : std::string(breaks, '\n');
    breaks = 0;
    std::size_t slashes = 0;
    while (slashes < part.size() && part[part.size() - 1 - slashes] == '\\')
      ++slashes;
    joined = escapes && !last && slashes % 2 == 1;
    value += joined ? part.substr(0, part.size() - 1) : part;
  }
  return value;
}

std::optional<std::string> ScalarValue(std::string_view written) {
  const std::string_view text = StripSpace(written);
  if (text.empty() || text == "~" || text == "null" || text == "Null" ||
      text == "NULL")
    return std::nullopt;
  if (text.front() == '\'' || text.front() == '"') {
    const char quote = text.front();
    std::size_t end = 1;
    for (; end < text.size(); ++end) {
      if (quote == '"' && text[end] == '\\') {
        ++end;
      } else if (text[end] == quote) {
        if (quote == '"' || end + 1 >= text.size() || text[end + 1] != quote)
          break;
        ++end;
      }
    }
    if (end + 1 != text.size())
      BadPlan("a quoted value does not end with its quote");
    const std::string folded = Fold(text.substr(1, end - 1), quote == '"');
    if (quote == '"')
      return DoubleQuoted(folded);
    std::string value;
    for (std::size_t i = 0; i < folded.size(); ++i) {
      value += folded[i];
      if (folded[i] == '\'')
        ++i;
    }
    return value;
  }
  if (std::string_view("|>[]{}&*!%@`#,").find(text.front()) !=
      std::string_view::npos)
    BadPlan("a value is no plain text");
  std::string value = Fold(text, false);
  if (value.find(": ") != std::string::npos || value.back() == ':')
    BadPlan("a plain value holds a colon");
  if (const std::size_t comment = value.find(" #");
      comment != std::string::npos)
    value.resize(comment);
  return std::string(StripSpace(value));
}

std::string Lower(std::string_view text) {
  std::string lower(text);
  for (char& c : lower)
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c + 'a' - 'A');
  return lower;
}

/// The text after `name:` in the score's first such line that `accept`s it.
template<typename Accept>
void ScoreLine(std::string_view score, char name, Accept accept) {
  for (std::size_t line = 0; line < score.size();) {
    std::size_t end = score.find('\n', line);
    if (end == std::string_view::npos)
      end = score.size();
    const std::string_view text = score.substr(line, end - line);
    if (text.size() > 1 && text[0] == name && text[1] == ':' &&
        accept(StripSpace(text.substr(2))))
      return;
    line = end + 1;
  }
}

/// Reads digits off the front of `text`.
std::optional<double> TakeNumber(std::string_view& text, bool fraction) {
  std::size_t end = 0;
  while (end < text.size() && IsDigit(text[end]))
    ++end;
  if (end == 0)
    return std::nullopt;
  if (fraction && end + 1 < text.size() && text[end] == '.' &&
      IsDigit(text[end + 1])) {
    ++end;
    while (end < text.size() && IsDigit(text[end]))
      ++end;
  }
  const double value = std::stod(std::string(text.substr(0, end)));
  text = text.substr(end);
  return value;
}

/// Takes `number/number`.
bool TakeFraction(std::string_view& text, double* top, double* bottom) {
  std::string_view rest = text;
  const auto first = TakeNumber(rest, false);
  if (!first || rest.empty() || rest.front() != '/')
    return false;
  rest.remove_prefix(1);
  const auto second = TakeNumber(rest, false);
  if (!second || *second == 0.0)
    return false;
  *top = *first;
  *bottom = *second;
  text = rest;
  return true;
}

std::string MetaText(const PlanValues& plan, std::string_view key) {
  const auto found = plan.find(key);
  if (found == plan.end())
    return "N/A";
  const std::string text(StripSpace(found->second));
  return text.empty() || text == "-1" || text == "None" || text == "none" ||
                 text == "null"
             ? "N/A"
             : text;
}

/// A rough guess where upstream runs a language classifier.
std::string GuessLanguage(std::string_view words) {
  std::size_t han = 0;
  std::size_t vietnamese = 0;
  std::size_t characters = 0;
  for (std::size_t at = 0; at < words.size();) {
    const char32_t c = NextCharacter(words, at);
    if (IsSpace(c))
      continue;
    ++characters;
    if (c >= 0x3040 && c <= 0x30FF)
      return "ja";
    if ((c >= 0xAC00 && c <= 0xD7A3) || (c >= 0x1100 && c <= 0x11FF))
      return "ko";
    if (c >= 0x0E00 && c <= 0x0E7F)
      return "th";
    if (c == 0x0456 || c == 0x0457 || c == 0x0454 || c == 0x0491)
      return "uk";
    if (c >= 0x0370 && c <= 0x03FF)
      return "el";
    if (c >= 0x0590 && c <= 0x05FF)
      return "he";
    if (c >= 0x0600 && c <= 0x06FF)
      return "ar";
    if (c >= 0x0900 && c <= 0x097F)
      return "hi";
    han += c >= 0x4E00 && c <= 0x9FFF ? 1 : 0;
    // Horned vowels, the barred d and the vowels with stacked marks.
    vietnamese += c == 0x01A0 || c == 0x01A1 || c == 0x01AF || c == 0x01B0 ||
                          c == 0x0110 || c == 0x0111 ||
                          (c >= 0x1EA0 && c <= 0x1EF9)
                      ? 1
                      : 0;
  }
  if (han != 0)
    return "zh";
  if (vietnamese * 20 > characters)
    return "vi";
  for (std::size_t at = 0; at < words.size();) {
    const char32_t c = NextCharacter(words, at);
    if (c >= 0x0400 && c <= 0x04FF)
      return "ru";
  }
  return "en";
}

}  // namespace

std::string TrimSpace(std::string_view text) {
  return std::string(StripSpace(text));
}

std::size_t CharacterCount(std::string_view text) {
  std::size_t count = 0;
  for (std::size_t at = 0; at < text.size(); ++count)
    (void)NextCharacter(text, at);
  return count;
}

bool IsInstrumental(std::string_view lyrics) {
  return std::ranges::all_of(SplitLines(lyrics), [](std::string_view line) {
    return IsTagLine(StripSpace(Strip(StripSpace(line), IsMark)));
  });
}

std::string UserPrompt(std::string_view caption, std::string_view lyrics) {
  std::string body;
  for (const std::string_view line : SplitLines(DropByteOrderMark(lyrics))) {
    if (!body.empty() || line.data() != DropByteOrderMark(lyrics).data())
      body += '\n';
    body += StripSpace(line);
  }
  if (IsInstrumental(body))
    body = "[Instrumental]";
  std::string prompt = "# Caption\n";
  prompt += StripSpace(DropByteOrderMark(caption));
  prompt += "\n\n# Lyric\n" + body + "\n";
  std::size_t at = 0;
  for (std::size_t i = 0; i < kMaxPromptCharacters && at < prompt.size(); ++i)
    (void)NextCharacter(prompt, at);
  prompt.resize(at);
  return prompt;
}

std::string ChatPrompt(std::string_view user, bool write_score) {
  std::string chat =
      "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based "
      "on the given conditions:<|im_end|>\n<|im_start|>user\n";
  chat += user;
  chat += "\n\n# Reference\nnone\nuse_abc: ";
  chat += write_score ? "true" : "false";
  return chat + "<|im_end|>\n<|im_start|>assistant\n";
}

PlanValues ParsePlan(std::string_view plan) {
  PlanValues values;
  for (const Field& field : Fields(plan)) {
    const auto value = ScalarValue(
        plan.substr(field.value_begin, field.end - field.value_begin));
    if (!value || value->empty() || *value == "N/A" ||
        std::ranges::find(kPlanFields, field.key) == kPlanFields.end())
      continue;
    if (field.key == "caption") {
      const std::string text(StripSpace(*value));
      const std::string lower = Lower(text);
      if (!text.empty() && lower != "n/a" && lower != "none" && lower != "null")
        values.emplace(field.key, text);
      continue;
    }
    values.emplace(field.key, *value);
  }
  return values;
}

std::string SetPlanField(std::string_view plan, std::string_view key,
                         std::string_view value) {
  const std::string line =
      std::string(key).append(": ").append(value);
  for (const Field& field : Fields(plan))
    if (field.key == key)
      return std::string(plan.substr(0, field.begin)) + line +
             std::string(plan.substr(field.end));
  const std::size_t end = Body(plan).end;
  std::string_view head = plan.substr(0, end);
  head = head.substr(0, head.find_last_not_of(" \t\r\n") + 1);
  return std::string(head) + "\n" + line + "\n" + std::string(plan.substr(end));
}

std::optional<std::string> ForcePlan(std::string_view plan,
                                     const PlanValues& given) {
  const std::vector<Field> fields = Fields(plan);
  for (std::size_t order = 0; order < kPlanFields.size(); ++order) {
    const auto wanted = given.find(kPlanFields[order]);
    if (wanted == given.end())
      continue;
    std::size_t cut = Body(plan).end;
    bool written = false;
    for (const Field& field : fields) {
      if (field.key == wanted->first) {
        const std::string_view first_line = plan.substr(
            field.value_begin,
            std::min(plan.find('\n', field.value_begin), field.end) -
                field.value_begin);
        if (StripSpace(first_line) == wanted->second)
          written = true;
        cut = field.begin;
        break;
      }
      const auto place = std::ranges::find(kPlanFields, field.key);
      if (static_cast<std::size_t>(place - kPlanFields.begin()) > order &&
          place != kPlanFields.end())
        cut = std::min(cut, field.begin);
    }
    if (!written)
      return std::string(plan.substr(0, cut)) + wanted->first + ": " +
             wanted->second + "\n";
  }
  return std::nullopt;
}

std::string PlanLanguage(std::string_view code) {
  const bool boolean =
      code == "no" || code == "on" || code == "off" || code == "yes";
  return boolean ? "'" + std::string(code) + "'" : std::string(code);
}

std::string CompleteScore(std::string_view score) {
  std::size_t body = std::string_view::npos;
  for (std::size_t line = 0; line < score.size();) {
    const std::size_t end = score.find('\n', line);
    if (end == std::string_view::npos)
      return {};
    if (score.substr(line).starts_with("K:")) {
      body = end + 1;
      break;
    }
    line = end + 1;
  }
  if (body == std::string_view::npos)
    return {};
  // Blank what can hold a bar character without being one: comments, header
  // lines and quoted chord names.
  std::string notes(score.substr(body));
  for (std::size_t line = 0; line < notes.size();) {
    std::size_t end = notes.find('\n', line);
    if (end == std::string::npos)
      end = notes.size();
    const std::size_t start =
        std::min(notes.find_first_not_of(" \t\r", line), end);
    const bool header = start < end && (notes[start] == '%' ||
                                        (start + 1 < end &&
                                         IsLetter(notes[start]) &&
                                         notes[start + 1] == ':'));
    if (header)
      std::fill(notes.begin() + static_cast<std::ptrdiff_t>(line),
                notes.begin() + static_cast<std::ptrdiff_t>(end), ' ');
    for (std::size_t i = line; i < end; ++i) {
      std::size_t stop = i;
      if (notes[i] == '%') {
        stop = end;
      } else if (notes[i] == '"') {
        const std::size_t quote = notes.find('"', i + 1);
        if (quote < end)
          stop = quote + 1;
      }
      for (; i < stop; ++i)
        notes[i] = ' ';
    }
    line = end + 1;
  }
  std::size_t boundary = 0;
  for (std::size_t i = 0; i < notes.size(); ++i) {
    if (notes[i] == '|') {
      const char next = i + 1 < notes.size() ? notes[i + 1] : '\0';
      i += next == '|' || next == ']' || next == ':' ? 1 : 0;
      boundary = i + 1;
    } else if (notes[i] == ':' && i + 1 < notes.size() && notes[i + 1] == '|') {
      ++i;
      boundary = i + 1;
    }
  }
  if (std::string_view(notes).substr(0, boundary).find_first_of(
          "ABCDEFGabcdefgzZ") == std::string_view::npos)
    return {};
  return std::string(score.substr(0, body + boundary));
}

PlanValues ScoreValues(std::string_view score) {
  PlanValues values;
  ScoreLine(score, 'K', [&](std::string_view text) {
    if (text.empty() || text[0] < 'A' || text[0] > 'G')
      return false;
    std::string key(1, text[0]);
    text.remove_prefix(1);
    if (!text.empty() && (text[0] == '#' || text[0] == 'b')) {
      key += text[0] == 'b' ? "♭" : "#";
      text.remove_prefix(1);
    }
    text = StripSpace(text);
    const bool minor = text == "m" || text == "min" || text == "minor";
    if (!minor && !text.empty() && text != "maj" && text != "major")
      return false;
    values["keyscale"] = key + (minor ? " minor" : " major");
    return true;
  });
  double top = 0.0;
  double bottom = 0.0;
  ScoreLine(score, 'M', [&](std::string_view text) {
    if (!TakeFraction(text, &top, &bottom) || !text.empty())
      return false;
    values["timesignature"] = NumberText(top);
    return true;
  });
  ScoreLine(score, 'Q', [&](std::string_view text) {
    double quarters = 1.0;
    if (TakeFraction(text, &top, &bottom)) {
      text = StripSpace(text);
      if (text.empty() || text.front() != '=')
        return false;
      text = StripSpace(text.substr(1));
      quarters = 4.0 * top / bottom;
    }
    const auto tempo = TakeNumber(text, true);
    if (!tempo || !text.empty())
      return false;
    values["bpm"] = NumberText(std::round(*tempo * quarters * 10.0) / 10.0);
    return true;
  });
  return values;
}

std::string LyricLanguage(const Condition& condition) {
  std::string words;
  for (std::size_t at = 0; at < condition.lyrics.size(); ++at) {
    if (condition.lyrics[at] == '[') {
      const std::size_t end = condition.lyrics.find(']', at);
      if (end != std::string::npos) {
        at = end;
        words += ' ';
        continue;
      }
    }
    words += condition.lyrics[at];
  }
  if (StripSpace(words).empty())
    return "zxx";
  if (const auto found = condition.plan.find("language");
      found != condition.plan.end()) {
    const std::string first(
        StripSpace(std::string_view(found->second)
                       .substr(0, found->second.find(','))));
    if (!first.empty() && first != "unknown" && first != "und" &&
        first != "zxx" && first != "None" && first != "none" &&
        first != "null" && first != "N/A")
      return first;
  }
  return GuessLanguage(words);
}

std::string PromptText(const Condition& condition) {
  std::string metre = MetaText(condition.plan, "timesignature");
  constexpr std::string_view kSuffix = "time signature";
  if (const std::size_t at = metre.find(kSuffix); at != std::string::npos) {
    metre.erase(at, kSuffix.size());
    metre = StripSpace(metre);
    if (metre.empty())
      metre = "N/A";
  }
  return "# Instruction\nGenerate audio semantic tokens based on the given "
         "conditions:\n\n# Caption\n" +
         condition.caption + "\n\n# Metas\n- bpm: " +
         MetaText(condition.plan, "bpm") + "\n- timesignature: " + metre +
         "\n- keyscale: " + MetaText(condition.plan, "keyscale") +
         "\n- duration: " + NumberText(std::ceil(condition.seconds)) +
         " seconds\n<|endoftext|>\n";
}

std::string LyricText(const Condition& condition) {
  return "# Languages\n" + LyricLanguage(condition) + "\n\n# Lyric\n" +
         condition.lyrics + "<|endoftext|>\n";
}

std::string NumberText(double value) {
  char text[40];
  std::snprintf(text, sizeof(text), "%.15g", value);
  return text;
}

}  // namespace gufo::models::ace_music_flash
