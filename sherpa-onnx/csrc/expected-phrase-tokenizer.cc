// sherpa-onnx/csrc/expected-phrase-tokenizer.cc
//
// Copyright (c) 2026 Apakabarlabs

#include "sherpa-onnx/csrc/expected-phrase-tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/text-utils.h"
#include "utf8proc.h"  // NOLINT

namespace sherpa_onnx {
namespace {

constexpr char32_t kBoundary = U'\u2581';

bool IsBoundary(char32_t ch) {
  switch (ch) {
    case U' ':
    case U'\t':
    case U'\n':
    case U'\f':
    case U'\r':
    case U'\u1680':
    case U'\u200b':
    case U'\u200c':
    case U'\u200e':
    case U'\u200f':
    case U'\u2028':
    case U'\u2029':
    case kBoundary:
    case U'\ufeff':
    case U'\ufffd':
      return true;
    default:
      return false;
  }
}

bool IsRemoved(char32_t ch) {
  return (ch > 0 && ch < U'\t') || ch == U'\v' ||
         (ch > U'\r' && ch < U' ') ||
         ch == U'\u007f' || ch == U'\u008f' || ch == U'\u009f';
}

void EncodeWord(const std::u32string &word, const SymbolTable &symbols,
                int32_t unknown, std::vector<int32_t> *output,
                const std::string &mask, std::vector<bool> *unboosted) {
  std::vector<std::u32string> pieces;
  pieces.reserve(word.size());
  for (char32_t ch : word) {
    pieces.emplace_back(1, ch);
  }

  while (pieces.size() > 1) {
    std::pair<int32_t, std::size_t> best{
        std::numeric_limits<int32_t>::max(), 0};
    std::size_t offset = pieces.size();
    for (std::size_t i = 0; i + 1 < pieces.size(); ++i) {
      const auto merged = Utf32ToUtf8(pieces[i] + pieces[i + 1]);
      if (symbols.Contains(merged)) {
        // Ultra's export orders merges by result ID and then left-piece length.
        auto rank = std::make_pair(symbols[merged], pieces[i].size());
        if (rank < best) {
          best = rank;
          offset = i;
        }
      }
    }
    if (offset == pieces.size()) {
      break;
    }
    pieces[offset] += pieces[offset + 1];
    pieces.erase(pieces.begin() + offset + 1);
  }

  std::size_t start = 0;
  for (const auto &piece : pieces) {
    const auto end = start + piece.size();
    const bool blocked = std::find(mask.begin() + start, mask.begin() + end,
                                   '1') != mask.begin() + end;
    start = end;
    const auto text = Utf32ToUtf8(piece);
    if (symbols.Contains(text)) {
      output->push_back(symbols[text]);
    } else if (output->empty() || output->back() != unknown) {
      output->push_back(unknown);
    } else {
      unboosted->back() = unboosted->back() || blocked;
      continue;
    }
    unboosted->push_back(blocked);
  }
}

}  // namespace

std::vector<int32_t> EncodeExpectedPhrase(const std::string &text,
                                          const SymbolTable &symbols) {
  std::vector<bool> unboosted;
  return EncodeExpectedPhrase(text, symbols, "", &unboosted);
}

std::vector<int32_t> EncodeExpectedPhrase(
    const std::string &text, const SymbolTable &symbols,
    const std::string &mask, std::vector<bool> *unboosted) {
  unboosted->clear();
  if (text.empty() || !symbols.Contains("<unk>") ||
      !symbols.Contains(Utf32ToUtf8(std::u32string(1, kBoundary)))) {
    return {};
  }
  utf8proc_uint8_t *normalized = nullptr;
  const auto options = static_cast<utf8proc_option_t>(
      UTF8PROC_STABLE | UTF8PROC_COMPAT | UTF8PROC_COMPOSE);
  const auto size = utf8proc_map(
      reinterpret_cast<const utf8proc_uint8_t *>(text.data()), text.size(),
      &normalized, options);
  const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> storage(
      normalized, &std::free);
  if (size < 0) {
    return {};
  }
  const auto scalars = Utf8ToUtf32(
      std::string(reinterpret_cast<const char *>(storage.get()), size));
  if (!mask.empty() && (mask.size() != scalars.size() ||
                        mask.find_first_not_of("01") != std::string::npos)) {
    return {};
  }

  const int32_t unknown = symbols["<unk>"];
  std::vector<int32_t> output;
  std::u32string word(1, kBoundary);
  std::string word_mask(1, '0');
  bool has_content = false;
  for (std::size_t i = 0; i < scalars.size(); ++i) {
    const auto ch = scalars[i];
    const char bit = mask.empty() ? '0' : mask[i];
    if (IsBoundary(ch)) {
      EncodeWord(word, symbols, unknown, &output, word_mask, unboosted);
      word.assign(1, kBoundary);
      word_mask.assign(1, bit);
    } else if (!IsRemoved(ch)) {
      has_content = true;
      word.push_back(ch);
      word_mask.push_back(bit);
    }
  }
  if (!has_content) {
    unboosted->clear();
    return {};
  }
  EncodeWord(word, symbols, unknown, &output, word_mask, unboosted);
  return output;
}

}  // namespace sherpa_onnx
