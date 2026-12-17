// sherpa-onnx/csrc/expected-phrase.h
//
// Copyright (c) 2026 Apakabarlabs

#ifndef SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_
#define SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sherpa_onnx {

class ExpectedPhrase {
 public:
  ExpectedPhrase(std::vector<int32_t> tokens, float bonus, int32_t top_k)
      : tokens_(std::move(tokens)),
        prefix_(tokens_.size()),
        bonus_(bonus),
        top_k_(top_k) {
    for (std::size_t i = 1; i < tokens_.size(); ++i) {
      prefix_[i] = Match(prefix_[i - 1], tokens_[i]);
    }
  }

  int32_t Next() const { return tokens_.empty() ? -1 : tokens_[matched_]; }

  void Advance(int32_t token) {
    if (!tokens_.empty()) {
      matched_ = Match(matched_, token);
      if (matched_ == tokens_.size()) {
        matched_ = prefix_.back();
      }
    }
  }

  int32_t Select(const float *logits, int32_t vocab_size, int32_t winner,
                 int32_t blank) const {
    const int32_t candidate = Next();
    if (bonus_ <= 0 || top_k_ <= 1 || winner == blank || candidate < 0 ||
        candidate >= vocab_size || candidate == blank || candidate == winner) {
      return winner;
    }

    const float score = logits[candidate];
    if (!std::isfinite(score) || score + bonus_ <= logits[winner]) {
      return winner;
    }

    // The rank of one candidate is enough. Match argmax's lower-ID tie break.
    int32_t ahead = 0;
    for (int32_t id = 0; id < vocab_size; ++id) {
      if (logits[id] > score || (logits[id] == score && id < candidate)) {
        if (++ahead == top_k_) {
          return winner;
        }
      }
    }
    return candidate;
  }

 private:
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
  std::size_t matched_ = 0;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_EXPECTED_PHRASE_H_
