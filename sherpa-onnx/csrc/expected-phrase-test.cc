// sherpa-onnx/csrc/expected-phrase-test.cc
//
// Copyright (c) 2026 Apakabarlabs

#include "sherpa-onnx/csrc/expected-phrase.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/expected-phrase-tokenizer.h"
#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

TEST(ExpectedPhrase, RetainsAnOverlappingPrefix) {
  ExpectedPhrase hint({1, 2, 1, 2, 3}, 2.0f, 3);
  for (int32_t token : {1, 2, 1, 2, 1, 2}) {
    hint.Advance(token);
  }
  EXPECT_EQ(hint.Next(), 3);
  hint.Advance(3);
  EXPECT_EQ(hint.Next(), -1);
}

TEST(ExpectedPhrase, StopsBoostingAfterTheFirstCompleteMatch) {
  ExpectedPhrase hint({1, 2, 1}, 2, 2);
  const float logits[] = {3, 2, 1, 0};
  EXPECT_EQ(hint.Select(logits, logits, 4, 0, 3), 1);
  for (int32_t token : {1, 2, 1, 1, 2}) {
    hint.Advance(token);
  }
  EXPECT_EQ(hint.Next(), -1);
  EXPECT_EQ(hint.Select(logits, logits, 4, 0, 3), 0);
}

TEST(ExpectedPhrase, BoostsOnlyEligibleNonblankCandidates) {
  constexpr int32_t blank = 4;
  const float masked = -std::numeric_limits<float>::infinity();
  const float logits[] = {3, 2, 1, masked, 0};
  EXPECT_EQ(ExpectedPhrase({1}, 2, 2).Select(logits, logits, 5, 0, blank), 1);
  EXPECT_EQ(ExpectedPhrase({1}, 2, 1).Select(logits, logits, 5, 0, blank), 0);
  EXPECT_EQ(ExpectedPhrase({1}, 1, 2).Select(logits, logits, 5, 0, blank), 0);
  EXPECT_EQ(ExpectedPhrase({1}, 0, 2).Select(logits, logits, 5, 0, blank), 0);
  EXPECT_EQ(ExpectedPhrase({3}, 9, 5).Select(logits, logits, 5, 0, blank), 0);
  EXPECT_EQ(ExpectedPhrase({1}, 9, 5).Select(logits, logits, 5, blank, blank),
            blank);
}

TEST(ExpectedPhrase, BreaksTopKTiesByLowerTokenId) {
  const float logits[] = {3, 2, 2, 0};
  EXPECT_EQ(ExpectedPhrase({1}, 2, 2).Select(logits, logits, 4, 0, 3), 1);
  EXPECT_EQ(ExpectedPhrase({2}, 2, 2).Select(logits, logits, 4, 0, 3), 0);
}

TEST(ExpectedPhrase, RawJointRankLimitsTheCandidatesBeforeScriptMasking) {
  constexpr int32_t candidate = 64;
  constexpr int32_t blank = 65;
  std::vector<float> raw(66, 9.8f);
  raw[0] = 10.0f;
  raw[candidate] = 9.7f;
  raw[blank] = 0.0f;
  auto masked = raw;
  std::fill(masked.begin() + 1, masked.begin() + candidate,
            -std::numeric_limits<float>::infinity());
  ExpectedPhrase hint({candidate}, 0.5f, 8);

  EXPECT_EQ(hint.Select(raw.data(), masked.data(), raw.size(), 0, blank), 0);
  raw[candidate - 1] = 9.6f;
  EXPECT_EQ(hint.Select(raw.data(), masked.data(), raw.size(), 0, blank),
            candidate);
}

TEST(ExpectedPhrase, MatchesSentencePieceWithAnUnknownMergePartAndNul) {
  const SymbolTable tokens(
      "<unk> 0\n▁ 1\n▁x 2\ns 3\n▁s 4\n", false);
  EXPECT_EQ(EncodeExpectedPhrase("x", tokens), (std::vector<int32_t>{2}));
  EXPECT_EQ(EncodeExpectedPhrase(std::string("\0s", 2), tokens),
            (std::vector<int32_t>{1, 0, 3}));
  EXPECT_EQ(EncodeExpectedPhrase("\u0085", tokens),
            (std::vector<int32_t>{1, 0}));
  for (const auto *empty : {"", "  ", "  \t", "\u2581", "\u200b"}) {
    EXPECT_TRUE(EncodeExpectedPhrase(empty, tokens).empty());
  }
}

TEST(ExpectedPhrase, TokenizesWithUltraBoundariesAndUnknownRuns) {
  const SymbolTable tokens(
      "<unk> 0\n▁ 1\na 2\nb 3\n▁a 4\n▁b 5\n", false);
  EXPECT_EQ(EncodeExpectedPhrase("a  b", tokens),
            (std::vector<int32_t>{4, 1, 5}));
  EXPECT_EQ(EncodeExpectedPhrase("🦊🤷", tokens),
            (std::vector<int32_t>{1, 0}));
  EXPECT_EQ(EncodeExpectedPhrase("ａ\t\x01" "b", tokens),
            (std::vector<int32_t>{4, 5}));
}

}  // namespace sherpa_onnx
