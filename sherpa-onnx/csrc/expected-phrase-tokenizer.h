// sherpa-onnx/csrc/expected-phrase-tokenizer.h
//
// Copyright (c) 2026 Apakabarlabs

#ifndef SHERPA_ONNX_CSRC_EXPECTED_PHRASE_TOKENIZER_H_
#define SHERPA_ONNX_CSRC_EXPECTED_PHRASE_TOKENIZER_H_

#include <cstdint>
#include <string>
#include <vector>

namespace sherpa_onnx {

class SymbolTable;

std::vector<int32_t> EncodeExpectedPhrase(const std::string &text,
                                          const SymbolTable &symbols);

// Project an optional ASCII mask over NFKC scalars onto the merged pieces.
// A malformed mask produces no tokens.
std::vector<int32_t> EncodeExpectedPhrase(
    const std::string &text, const SymbolTable &symbols,
    const std::string &mask, std::vector<bool> *unboosted);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_EXPECTED_PHRASE_TOKENIZER_H_
