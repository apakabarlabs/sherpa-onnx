// sherpa-onnx/csrc/tdt-number.h
//
// Copyright (c) 2026 Apakabarlabs

#ifndef SHERPA_ONNX_CSRC_TDT_NUMBER_H_
#define SHERPA_ONNX_CSRC_TDT_NUMBER_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "sherpa-onnx/csrc/symbol-table.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

// On courses 11/18/21/29 the largest lead in a correct number was
// 5.62 logits and the smallest for a skipped digit was 10.05.
constexpr float kNumberContinuationMargin = 8.0f;

inline bool CheckNumberJump(int32_t duration, bool guided,
                            const SymbolTable *symbols, int32_t token) {
  return duration == 3 && guided && symbols && IsNumberPiece((*symbols)[token]);
}

// Revisit this frame with the updated decoder state only when the model
// itself strongly predicts another number piece, before any phrase bonus.
inline bool NumberContinues(const float *scores, int32_t count,
                            const SymbolTable &symbols) {
  if (count < 2) {
    return false;
  }
  const auto best = std::max_element(scores, scores + count);
  if (!std::isfinite(*best) ||
      !IsNumberPiece(symbols[static_cast<int32_t>(best - scores)])) {
    return false;
  }
  float second = -std::numeric_limits<float>::infinity();
  for (auto p = scores; p != scores + count; ++p) {
    if (p != best) {
      second = std::max(second, *p);
    }
  }
  return *best - second >= kNumberContinuationMargin;
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_TDT_NUMBER_H_
