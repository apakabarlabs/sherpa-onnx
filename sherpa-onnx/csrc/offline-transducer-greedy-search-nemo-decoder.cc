// sherpa-onnx/csrc/offline-transducer-greedy-search-nemo-decoder.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-greedy-search-nemo-decoder.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/expected-phrase-tokenizer.h"
#include "sherpa-onnx/csrc/expected-phrase.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/offline-stream.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/tdt-number.h"

namespace sherpa_onnx {

static std::pair<Ort::Value, Ort::Value> BuildDecoderInput(
    int32_t token, OrtAllocator *allocator) {
  std::array<int64_t, 2> shape{1, 1};

  Ort::Value decoder_input =
      Ort::Value::CreateTensor<int32_t>(allocator, shape.data(), shape.size());

  std::array<int64_t, 1> length_shape{1};
  Ort::Value decoder_input_length = Ort::Value::CreateTensor<int32_t>(
      allocator, length_shape.data(), length_shape.size());

  int32_t *p = decoder_input.GetTensorMutableData<int32_t>();

  int32_t *p_length = decoder_input_length.GetTensorMutableData<int32_t>();

  p[0] = token;

  p_length[0] = 1;

  return {std::move(decoder_input), std::move(decoder_input_length)};
}

// Adds -infinity to the score of every token written outside the alphabet the
// speech is read in, so that the best of the alphabet's own tokens is taken.
static void KeepToTheScript(float *p_logit, int32_t vocab_size,
                            const std::vector<float> &outside_script) {
  if (outside_script.empty()) {
    return;
  }

  for (int32_t i = 0; i != vocab_size; ++i) {
    p_logit[i] += outside_script[i];
  }
}

static OfflineTransducerDecoderResult DecodeOne(
    const float *p, int32_t num_rows, int32_t num_cols,
    OfflineTransducerNeMoModel *model, float blank_penalty,
    const std::vector<float> &outside_script) {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  OfflineTransducerDecoderResult ans;

  int32_t vocab_size = model->VocabSize();
  int32_t blank_id = vocab_size - 1;
  int32_t max_symbols_per_frame = 10;

  auto decoder_input_pair = BuildDecoderInput(blank_id, model->Allocator());

  std::pair<Ort::Value, std::vector<Ort::Value>> decoder_output_pair =
      model->RunDecoder(std::move(decoder_input_pair.first),
                        std::move(decoder_input_pair.second),
                        model->GetDecoderInitStates(1));

  std::array<int64_t, 3> encoder_shape{1, num_cols, 1};

  for (int32_t t = 0; t != num_rows; ++t) {
    Ort::Value cur_encoder_out = Ort::Value::CreateTensor(
        memory_info, const_cast<float *>(p) + t * num_cols, num_cols,
        encoder_shape.data(), encoder_shape.size());

    for (int32_t q = 0; q != max_symbols_per_frame; ++q) {
      Ort::Value logit = model->RunJoiner(View(&cur_encoder_out),
                                          View(&decoder_output_pair.first));

      float *p_logit = logit.GetTensorMutableData<float>();
      if (blank_penalty > 0) {
        p_logit[blank_id] -= blank_penalty;
      }
      KeepToTheScript(p_logit, vocab_size, outside_script);

      auto y = static_cast<int32_t>(std::distance(
          static_cast<const float *>(p_logit),
          std::max_element(static_cast<const float *>(p_logit),
                           static_cast<const float *>(p_logit) + vocab_size)));

      // Apply LogSoftmax and get log probability for selected token
      LogSoftmax(p_logit, vocab_size);
      float log_prob = p_logit[y];

      if (y != blank_id) {
        ans.tokens.push_back(y);
        ans.timestamps.push_back(t);
        ans.ys_log_probs.push_back(log_prob);

        decoder_input_pair = BuildDecoderInput(y, model->Allocator());

        decoder_output_pair =
            model->RunDecoder(std::move(decoder_input_pair.first),
                              std::move(decoder_input_pair.second),
                              std::move(decoder_output_pair.second));
      } else {
        break;
      }  // if (y != blank_id)
    }
  }  // for (int32_t i = 0; i != num_rows; ++i)

  return ans;
}

static OfflineTransducerDecoderResult DecodeOneTDT(
    const float *p, int32_t num_rows, int32_t num_cols,
    OfflineTransducerNeMoModel *model, float blank_penalty,
    const std::vector<float> &outside_script, ExpectedPhrases hint,
    const SymbolTable *symbols) {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  OfflineTransducerDecoderResult ans;

  int32_t vocab_size = model->VocabSize();
  int32_t blank_id = vocab_size - 1;

  auto decoder_input_pair = BuildDecoderInput(blank_id, model->Allocator());

  std::pair<Ort::Value, std::vector<Ort::Value>> decoder_output_pair =
      model->RunDecoder(std::move(decoder_input_pair.first),
                        std::move(decoder_input_pair.second),
                        model->GetDecoderInitStates(1));

  std::array<int64_t, 3> encoder_shape{1, num_cols, 1};

  int32_t max_tokens_per_frame = 5;
  int32_t tokens_this_frame = 0;

  int32_t skip = 0;
  std::vector<float> token_logits_copy(
      vocab_size);  // Reusable buffer for LogSoftmax
  for (int32_t t = 0; t < num_rows; t += skip) {
    Ort::Value cur_encoder_out = Ort::Value::CreateTensor(
        memory_info, const_cast<float *>(p) + t * num_cols, num_cols,
        encoder_shape.data(), encoder_shape.size());

    Ort::Value logit = model->RunJoiner(View(&cur_encoder_out),
                                        View(&decoder_output_pair.first));

    auto shape = logit.GetTensorTypeAndShapeInfo().GetShape();

    float *p_logit = logit.GetTensorMutableData<float>();
    const bool has_candidate = hint.HasCandidate();
    if (has_candidate) {
      std::copy_n(p_logit, vocab_size, token_logits_copy.begin());
    }
    if (blank_penalty > 0) {
      p_logit[blank_id] -= blank_penalty;
    }
    KeepToTheScript(p_logit, vocab_size, outside_script);

    int32_t output_size = shape.back();
    int32_t num_durations = output_size - vocab_size;

    // Split logits into token and duration logits
    const float *token_logits = p_logit;
    const float *duration_logits = p_logit + vocab_size;

    auto y = static_cast<int32_t>(std::distance(
        token_logits,
        std::max_element(token_logits, token_logits + vocab_size)));
    const int32_t winner = y;
    if (has_candidate) {
      y = hint.Select(token_logits_copy.data(), token_logits, vocab_size, y,
                      blank_id);
    }

    // Apply LogSoftmax to token logits and get log probability
    std::copy(token_logits, token_logits + vocab_size,
              token_logits_copy.begin());
    LogSoftmax(token_logits_copy.data(), vocab_size);
    float log_prob = token_logits_copy[y];

    // note that skip can be 0
    skip = static_cast<int32_t>(std::distance(
        duration_logits,
        std::max_element(duration_logits, duration_logits + num_durations)));
    if (y != winner && y != blank_id) {
      skip = 0;
    }
    skip = hint.Step(skip);

    if (y != blank_id) {
      hint.Advance(y);
      ans.tokens.push_back(y);
      ans.timestamps.push_back(t);
      ans.durations.push_back(skip);
      ans.ys_log_probs.push_back(log_prob);

      decoder_input_pair = BuildDecoderInput(y, model->Allocator());

      decoder_output_pair =
          model->RunDecoder(std::move(decoder_input_pair.first),
                            std::move(decoder_input_pair.second),
                            std::move(decoder_output_pair.second));

      tokens_this_frame += 1;
      if (tokens_this_frame < max_tokens_per_frame &&
          CheckNumberJump(skip, !hint.Empty(), symbols, y)) {
        auto probe = model->RunJoiner(View(&cur_encoder_out),
                                      View(&decoder_output_pair.first));
        float *scores = probe.GetTensorMutableData<float>();
        KeepToTheScript(scores, vocab_size, outside_script);
        if (NumberContinues(scores, vocab_size, *symbols)) {
          skip = 0;
          ans.durations.back() = 0;
        }
      }
    }

    if (skip > 0) {
      tokens_this_frame = 0;
    }

    if (tokens_this_frame >= max_tokens_per_frame) {
      tokens_this_frame = 0;
      skip = 1;
    }

    if (y == blank_id && skip == 0) {
      tokens_this_frame = 0;
      skip = 1;
    }
  }  // for (int32_t t = 0; t < num_rows; t += skip)

  return ans;
}

ExpectedPhrases::ExpectedPhrases(const OfflineStream &stream,
                                 const SymbolTable &symbols) {
  const float bonus = stream.GetOptionFloat("expected_phrase_bonus");
  const int32_t top_k = stream.GetOptionInt("expected_phrase_top_k");
  if (!std::isfinite(bonus) || bonus <= 0 || top_k <= 1 ||
      top_k > kExpectedPhraseJointCandidates) {
    return;
  }
  max_skip_ = std::max(0, stream.GetOptionInt("expected_phrase_max_skip"));
  const int32_t resync_words =
      std::max(0, stream.GetOptionInt("expected_phrase_resync_words"));
  if (resync_words > 0) {
    starts_word_.resize(symbols.NumSymbols());
    for (int32_t id = 0; id < symbols.NumSymbols(); ++id) {
      const std::string piece = symbols[id];
      starts_word_[id] = (!piece.empty() && piece[0] == ' ') ||
                         piece.rfind("\xe2\x96\x81", 0) == 0;
    }
  }

  std::string key = "expected_phrase";
  for (std::size_t i = 1; ; ++i) {
    const auto &text = stream.GetOption(key);
    if (text.empty()) {
      break;
    }
    std::vector<bool> unboosted;
    auto tokens = EncodeExpectedPhrase(text, symbols,
                                       stream.GetOption(key + "_mask"),
                                       &unboosted);
    if (!tokens.empty()) {
      std::vector<bool> word_starts;
      if (resync_words > 0) {
        for (int32_t token : tokens) {
          word_starts.push_back(starts_word_[token]);
        }
      }
      phrases_.emplace_back(std::move(tokens), bonus, top_k,
                            std::move(unboosted));
      phrases_.back().AllowResync(std::move(word_starts), resync_words);
    }
    key = "expected_phrase_" + std::to_string(i);
  }
}

std::vector<OfflineTransducerDecoderResult>
OfflineTransducerGreedySearchNeMoDecoder::Decode(
    Ort::Value encoder_out, Ort::Value encoder_out_length,
    OfflineStream **ss, int32_t n) {
  auto shape = encoder_out.GetTensorTypeAndShapeInfo().GetShape();

  int32_t batch_size = static_cast<int32_t>(shape[0]);
  int32_t dim1 = static_cast<int32_t>(shape[1]);
  int32_t dim2 = static_cast<int32_t>(shape[2]);

  auto length_type =
      encoder_out_length.GetTensorTypeAndShapeInfo().GetElementType();
  if ((length_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) &&
      (length_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)) {
    SHERPA_ONNX_LOGE("Unsupported encoder_out_length data type: %d",
                     static_cast<int32_t>(length_type));
    SHERPA_ONNX_EXIT(-1);
  }

  const float *p = encoder_out.GetTensorData<float>();

  std::vector<OfflineTransducerDecoderResult> ans(batch_size);

  for (int32_t i = 0; i != batch_size; ++i) {
    const float *this_p = p + dim1 * dim2 * i;
    int32_t this_len = length_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                           ? encoder_out_length.GetTensorData<int32_t>()[i]
                           : encoder_out_length.GetTensorData<int64_t>()[i];

    if (is_tdt_) {
      auto hint = ss && i < n && ss[i] && symbols_
                      ? ExpectedPhrases(*ss[i], *symbols_)
                      : ExpectedPhrases();
      ans[i] = DecodeOneTDT(this_p, this_len, dim2, model_, blank_penalty_,
                            outside_script_, std::move(hint), symbols_);
    } else {
      ans[i] = DecodeOne(this_p, this_len, dim2, model_, blank_penalty_,
                         outside_script_);
    }
  }

  return ans;
}

}  // namespace sherpa_onnx
