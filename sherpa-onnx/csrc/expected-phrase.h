// sherpa-onnx/csrc/expected-phrase.h
//
// Copyright (c) 2026 Apakabarlabs

#ifndef SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_
#define SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sherpa_onnx {

class OfflineStream;
class SymbolTable;

constexpr int32_t kExpectedPhraseJointCandidates = 64;

class ExpectedPhrase {
 public:
  ExpectedPhrase(std::vector<int32_t> tokens, float bonus, int32_t top_k,
                 std::vector<bool> unboosted = {})
      : tokens_(std::move(tokens)),
        prefix_(tokens_.size()),
        bonus_(bonus),
        top_k_(top_k),
        unboosted_(std::move(unboosted)) {
    for (std::size_t i = 1; i < tokens_.size(); ++i) {
      prefix_[i] = Match(prefix_[i - 1], tokens_[i]);
    }
  }

  int32_t Next() const {
    return matched_ < tokens_.size() ? tokens_[matched_] : -1;
  }

  // Lets a token that starts a word find its place again within `words` words
  // after the furthest match, when it breaks the match: a phrase otherwise
  // stops guiding at its first token the speech does not follow, such as an
  // unspoken comma. `word_starts` marks the phrase tokens that begin a word.
  void AllowResync(std::vector<bool> word_starts, int32_t words) {
    if (word_starts.size() == tokens_.size() && words > 0) {
      word_starts_ = std::move(word_starts);
      resync_words_ = words;
    }
  }

  void Advance(int32_t token, bool starts_word = false) {
    if (matched_ >= tokens_.size()) {
      return;
    }
    const std::size_t extended = Match(matched_, token);
    if (extended <= matched_ && starts_word) {
      const std::size_t found = Resync(token);
      matched_ = found > 0 ? found : extended;
    } else {
      matched_ = extended;
    }
    furthest_ = std::max(furthest_, matched_);
  }

  int32_t Select(const float *raw_logits, const float *logits,
                 int32_t vocab_size, int32_t winner, int32_t blank) const {
    const int32_t candidate = Next();
    if (bonus_ <= 0 || top_k_ <= 1 || winner == blank || candidate < 0 ||
        candidate >= vocab_size || candidate == blank || candidate == winner) {
      return winner;
    }

    // A natural match still advances the prefix even at an unboosted token.
    if (!unboosted_.empty() &&
        (matched_ >= unboosted_.size() || unboosted_[matched_])) {
      return winner;
    }
    const float score = logits[candidate];
    if (!std::isfinite(score) || score + bonus_ <= logits[winner]) {
      return winner;
    }

    int32_t raw_ahead = 0;
    int32_t eligible_ahead = 0;
    for (int32_t id = 0; id < vocab_size; ++id) {
      if (Ahead(raw_logits, id, candidate) &&
          ++raw_ahead == kExpectedPhraseJointCandidates) {
        return winner;
      }
      // Only the blank can be demoted and script masking never promotes a
      // token. Every remaining token ahead of a top-64 candidate was in top-64.
      if (std::isfinite(logits[id]) && Ahead(logits, id, candidate) &&
          ++eligible_ahead == top_k_) {
        return winner;
      }
    }
    return candidate;
  }

 private:
  static bool Ahead(const float *logits, int32_t id, int32_t candidate) {
    return logits[id] > logits[candidate] ||
           (logits[id] == logits[candidate] && id < candidate);
  }

  std::size_t Resync(int32_t token) const {
    int32_t words = 0;
    for (std::size_t at = furthest_; at < word_starts_.size(); ++at) {
      if (!word_starts_[at]) {
        continue;
      }
      if (++words > resync_words_) {
        break;
      }
      if (tokens_[at] == token) {
        return at + 1;
      }
    }
    return 0;
  }

  std::size_t Match(std::size_t length, int32_t token) const {
    while (length > 0 && tokens_[length] != token) {
      length = prefix_[length - 1];
    }
    if (tokens_[length] == token) {
      ++length;
    }
    return length;
  }

  std::vector<int32_t> tokens_;
  std::vector<std::size_t> prefix_;
  float bonus_;
  int32_t top_k_;
  std::vector<bool> unboosted_;
  std::vector<bool> word_starts_;
  int32_t resync_words_ = 0;
  std::size_t matched_ = 0;
  std::size_t furthest_ = 0;
};

class ExpectedPhrases {
 public:
  ExpectedPhrases() = default;
  ExpectedPhrases(const OfflineStream &stream, const SymbolTable &symbols);

  bool Empty() const { return phrases_.empty(); }

  bool HasCandidate() const {
    return std::any_of(phrases_.begin(), phrases_.end(),
                       [](const ExpectedPhrase &phrase) {
                         return phrase.Next() >= 0;
                       });
  }

  void Advance(int32_t token) {
    const bool starts_word =
        token >= 0 && static_cast<std::size_t>(token) < starts_word_.size() &&
        starts_word_[token];
    for (auto &phrase : phrases_) {
      phrase.Advance(token, starts_word);
    }
  }

  // How many frames a TDT duration may advance while a phrase still waits for
  // its next token. A longer jump steps over a short word the phrase expects
  // before the bonus is ever asked; 0 leaves the model's duration as it is.
  int32_t Step(int32_t skip) const {
    if (max_skip_ > 0 && skip > max_skip_ && HasCandidate()) {
      return max_skip_;
    }
    return skip;
  }

  int32_t Select(const float *raw_logits, const float *logits,
                 int32_t vocab_size, int32_t winner, int32_t blank) const {
    int32_t best = winner;
    for (const auto &phrase : phrases_) {
      if (phrase.Next() == winner) {
        return winner;
      }
      const int32_t candidate =
          phrase.Select(raw_logits, logits, vocab_size, winner, blank);
      if (candidate != winner &&
          (best == winner || raw_logits[candidate] > raw_logits[best])) {
        best = candidate;
      }
    }
    return best;
  }

 private:
  std::vector<ExpectedPhrase> phrases_;
  std::vector<bool> starts_word_;
  int32_t max_skip_ = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_
