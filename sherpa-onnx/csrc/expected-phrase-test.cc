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
#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/tdt-number.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

TEST(RemoveSpaceBetweenCjk, KeepSpaceBeforeCurrency) {
  EXPECT_EQ(RemoveSpaceBetweenCjk("between $35 and $45"),
            "between $35 and $45");
  EXPECT_EQ(RemoveSpaceBetweenCjk("你 好 ＄35"), "你好 ＄35");
  EXPECT_EQ(RemoveSpaceBetweenCjk("pay ＄35 , now ."), "pay ＄35, now.");
  EXPECT_EQ(RemoveSpaceBetweenCjk("pay €35 ?"), "pay €35?");
}

TEST(TdtNumber, NextDigitOnTheSameFrame) {
  const SymbolTable symbols("1 0\n2 1\n0 2\nde 3\n$ 4\n<blk> 5\n", false);
  EXPECT_TRUE(CheckNumberJump(3, true, &symbols, 0));
  EXPECT_TRUE(CheckNumberJump(3, true, &symbols, 4));
  EXPECT_FALSE(CheckNumberJump(3, false, &symbols, 0));
  EXPECT_FALSE(CheckNumberJump(2, true, &symbols, 0));
  EXPECT_FALSE(CheckNumberJump(3, true, &symbols, 3));
  EXPECT_FALSE(CheckNumberJump(3, true, nullptr, 0));

  // After the 1 in 12 or the 2 in 20, advancing three frames loses a digit.
  const float twelve[] = {-2, 17.6f, -1, 0, -2, -3};
  const float twenty[] = {-1, -2, 13.56f, 0, -2, -3};
  const float boundary[] = {-1, -2, 8, 0, -2, -3};
  const float ordinary[] = {-1, -2, 5.62f, 0, -2, -3};
  const float word[] = {-1, 0, -2, 17, -2, -3};
  EXPECT_TRUE(NumberContinues(twelve, 6, symbols));
  EXPECT_TRUE(NumberContinues(twenty, 6, symbols));
  EXPECT_TRUE(NumberContinues(boundary, 6, symbols));
  EXPECT_FALSE(NumberContinues(ordinary, 6, symbols));
  EXPECT_FALSE(NumberContinues(word, 6, symbols));
  EXPECT_TRUE(IsNumberPiece("€"));
  EXPECT_TRUE(IsNumberPiece("$"));
  EXPECT_FALSE(IsNumberPiece("12"));
  EXPECT_FALSE(IsNumberPiece("."));
}

class ExpectedPhrasesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    stream.SetOption("expected_phrase", "a");
    stream.SetOption("expected_phrase_1", "b");
    stream.SetOption("expected_phrase_2", "c");
    stream.SetOption("expected_phrase_bonus", "3");
    stream.SetOption("expected_phrase_top_k", "4");
  }

  OfflineStream stream{FeatureExtractorConfig{}};
  const SymbolTable symbols{"<unk> 0\n▁ 1\n▁a 2\n▁b 3\n▁c 4\n", false};
};

TEST_F(ExpectedPhrasesTest, SelectsHighestScoreAndKeepsFirstVariantOnTies) {
  const ExpectedPhrases hints(stream, symbols);
  float logits[] = {5, 0, 3, 4, 4, 0};
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 3);
  logits[4] = 4.5f;
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 4);
  logits[4] = 6;
  EXPECT_EQ(hints.Select(logits, logits, 6, 4, 5), 4);
}

TEST_F(ExpectedPhrasesTest, MaskedTokenNeedsNoHelpToAdvance) {
  stream.SetOption("expected_phrase", "a b c");
  stream.SetOption("expected_phrase_mask", "00100");
  stream.SetOption("expected_phrase_1", "a c");
  stream.SetOption("expected_phrase_1_mask", "001");
  stream.SetOption("expected_phrase_2", "");
  ExpectedPhrases hints(stream, symbols);
  const float logits[] = {5, 0, 4, 4, 4, 0};
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 2);
  hints.Advance(2);
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 0);
  const float natural[] = {4, 0, 4, 5, 4, 0};
  EXPECT_EQ(hints.Select(natural, natural, 6, 3, 5), 3);
  hints.Advance(3);
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 4);
}

TEST(ExpectedPhrase, MasksNormalizedScalarsAcrossPieceBoundaries) {
  const SymbolTable symbols(
      "<unk> 0\n▁ 1\n▁é 2\n1 3\n2 4\n▁d 5\no 6\ns 7\ndo 8\n▁do 9\n", false);
  std::vector<bool> mask;
  const auto tokens =
      EncodeExpectedPhrase("e\u0301 １２ dos", symbols, "00110111", &mask);
  EXPECT_EQ(tokens, (std::vector<int32_t>{2, 1, 3, 4, 9, 7}));
  EXPECT_EQ(mask, (std::vector<bool>{false, false, true, true, true, true}));
  EXPECT_EQ(EncodeExpectedPhrase("🦊🤷", symbols, "01", &mask),
            (std::vector<int32_t>{1, 0}));
  EXPECT_EQ(mask, (std::vector<bool>{false, true}));
  EXPECT_TRUE(EncodeExpectedPhrase("12", symbols, "1", &mask).empty());
  EXPECT_TRUE(EncodeExpectedPhrase("12", symbols, "1x", &mask).empty());
}

TEST_F(ExpectedPhrasesTest, StopsAtAnEmptyOrMissingOption) {
  const float logits[] = {5, 0, 3, 3, 4, 0};
  stream.SetOption("expected_phrase_1", "");
  const ExpectedPhrases hints(stream, symbols);
  EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5), 2);
  stream.SetOption("expected_phrase", "");
  EXPECT_FALSE(ExpectedPhrases(stream, symbols).HasCandidate());
  OfflineStream other{FeatureExtractorConfig{}};
  other.SetOption("expected_phrase_1", "b");
  other.SetOption("expected_phrase_bonus", "3");
  other.SetOption("expected_phrase_top_k", "4");
  EXPECT_FALSE(ExpectedPhrases(other, symbols).HasCandidate());
}

TEST_F(ExpectedPhrasesTest, AdvancesEveryVariantAndFinishesIndependently) {
  stream.SetOption("expected_phrase_1", "a b");
  stream.SetOption("expected_phrase_2", "a b c");
  ExpectedPhrases hints(stream, symbols);
  const float logits[] = {5, 0, 4, 4, 4, 0};
  for (int32_t token : {2, 3, 4}) {
    ASSERT_TRUE(hints.HasCandidate());
    ASSERT_EQ(hints.Select(logits, logits, 6, 0, 5), token);
    hints.Advance(token);
  }
  EXPECT_FALSE(hints.HasCandidate());
}

TEST_F(ExpectedPhrasesTest, AppliesMaskTopKAndBonusToEveryVariant) {
  const float raw[] = {5, 4, 1, 3, 4.5f, 0};
  const float excluded = -std::numeric_limits<float>::infinity();
  const float masked[] = {5, 4, 1, 3, excluded, 0};
  stream.SetOption("expected_phrase_top_k", "2");
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Select(raw, masked, 6, 0, 5), 0);
  stream.SetOption("expected_phrase_top_k", "3");
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Select(raw, masked, 6, 0, 5), 3);
  stream.SetOption("expected_phrase_bonus", "2");
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Select(raw, masked, 6, 0, 5), 0);
}

TEST_F(ExpectedPhrasesTest, CapsTheJumpOnlyWhileAPhraseWaits) {
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Step(4), 4);
  stream.SetOption("expected_phrase_max_skip", "2");
  ExpectedPhrases hints(stream, symbols);
  EXPECT_EQ(hints.Step(4), 2);
  EXPECT_EQ(hints.Step(2), 2);
  EXPECT_EQ(hints.Step(1), 1);
  EXPECT_EQ(hints.Step(0), 0);
  hints.Advance(2);
  hints.Advance(3);
  hints.Advance(4);
  EXPECT_FALSE(hints.HasCandidate());
  EXPECT_EQ(hints.Step(4), 4);
  stream.SetOption("expected_phrase_max_skip", "-1");
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Step(4), 4);
  stream.SetOption("expected_phrase_bonus", "0");
  stream.SetOption("expected_phrase_max_skip", "2");
  EXPECT_EQ(ExpectedPhrases(stream, symbols).Step(4), 4);
}

TEST_F(ExpectedPhrasesTest, FindsItsPlaceAgainOnlyWhenTheStreamAsks) {
  stream.SetOption("expected_phrase", "a b c");
  stream.SetOption("expected_phrase_1", "");
  const float logits[] = {5, 0, 4, 4, 4, 0};
  for (const char *words : {"0", "1"}) {
    stream.SetOption("expected_phrase_resync_words", words);
    ExpectedPhrases hints(stream, symbols);
    hints.Advance(2);
    hints.Advance(0);
    hints.Advance(3);
    EXPECT_EQ(hints.Select(logits, logits, 6, 0, 5),
              std::string(words) == "1" ? 4 : 2);
  }
}

TEST(ExpectedPhrase, StopsGuidingAtTheFirstBreakWithoutResync) {
  ExpectedPhrase hint({2, 5, 3, 4}, 3, 4);
  hint.Advance(2, true);
  hint.Advance(9);
  hint.Advance(3, true);
  EXPECT_EQ(hint.Next(), 2);
}

TEST(ExpectedPhrase, FindsItsPlaceAgainAtTheNextWord) {
  ExpectedPhrase hint({2, 5, 3, 4}, 3, 4);
  hint.AllowResync({true, false, true, true}, 1);
  hint.Advance(2, true);
  hint.Advance(9);
  EXPECT_EQ(hint.Next(), 2);
  hint.Advance(3, true);
  EXPECT_EQ(hint.Next(), 4);
}

TEST(ExpectedPhrase, ResyncsOnlyAtAWordStartWithinItsWords) {
  ExpectedPhrase within({2, 5, 3, 4}, 3, 4);
  within.AllowResync({true, false, true, true}, 1);
  within.Advance(2, true);
  within.Advance(9);
  within.Advance(4, true);
  EXPECT_EQ(within.Next(), 2);
  within.Advance(5);
  EXPECT_EQ(within.Next(), 2);

  ExpectedPhrase wider({2, 5, 3, 4}, 3, 4);
  wider.AllowResync({true, false, true, true}, 2);
  wider.Advance(2, true);
  wider.Advance(9);
  wider.Advance(4, true);
  EXPECT_EQ(wider.Next(), -1);
}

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
