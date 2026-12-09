// sherpa-onnx/c-api/c-api-script-test.cc
//
// Copyright (c)  2026  Apakabarlabs

#include <cstdlib>
#include <cstring>
#include <string>

#include "gtest/gtest.h"
#include "sherpa-onnx/c-api/c-api.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"

namespace {

constexpr const char *kModelDirectory = "SHERPA_ONNX_NEMO_TRANSDUCER_DIR";

bool HasLatinLetter(const std::string &text) {
  for (char c : text) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
  }
  return false;
}

class CApiScript : public ::testing::Test {
 protected:
  void SetUp() override {
    const char *dir = std::getenv(kModelDirectory);
    ASSERT_NE(dir, nullptr) << "set " << kModelDirectory
                            << " to an unpacked "
                               "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
    dir_ = dir;
    encoder_ = dir_ + "/encoder.int8.onnx";
    decoder_ = dir_ + "/decoder.int8.onnx";
    joiner_ = dir_ + "/joiner.int8.onnx";
    tokens_ = dir_ + "/tokens.txt";
    wave_ = SherpaOnnxReadWave((dir_ + "/test_wavs/en.wav").c_str());
    ASSERT_NE(wave_, nullptr) << "could not read " << dir_
                              << "/test_wavs/en.wav";

    SherpaOnnxOfflineRecognizerConfig config;
    std::memset(&config, 0, sizeof(config));
    config.feat_config.sample_rate = 16000;
    config.feat_config.feature_dim = 80;
    config.model_config.transducer.encoder = encoder_.c_str();
    config.model_config.transducer.decoder = decoder_.c_str();
    config.model_config.transducer.joiner = joiner_.c_str();
    config.model_config.tokens = tokens_.c_str();
    config.model_config.model_type = "nemo_transducer";
    config.model_config.num_threads = 2;
    config.decoding_method = "greedy_search";
    recognizer_ = SherpaOnnxCreateOfflineRecognizer(&config);
    ASSERT_NE(recognizer_, nullptr);
  }

  void TearDown() override {
    SherpaOnnxDestroyOfflineRecognizer(recognizer_);
    SherpaOnnxFreeWave(wave_);
  }

  std::string Heard() const {
    const SherpaOnnxOfflineStream *stream =
        SherpaOnnxCreateOfflineStream(recognizer_);
    SherpaOnnxAcceptWaveformOffline(stream, wave_->sample_rate, wave_->samples,
                                    wave_->num_samples);
    SherpaOnnxDecodeOfflineStream(recognizer_, stream);
    const SherpaOnnxOfflineRecognizerResult *result =
        SherpaOnnxGetOfflineStreamResult(stream);
    std::string text = result->text;
    SherpaOnnxDestroyOfflineRecognizerResult(result);
    SherpaOnnxDestroyOfflineStream(stream);
    return text;
  }

  std::string HeardByCxxNamedAtTheStart(const std::string &script) const {
    sherpa_onnx::OfflineRecognizerConfig config;
    config.model_config.transducer.encoder_filename = encoder_;
    config.model_config.transducer.decoder_filename = decoder_;
    config.model_config.transducer.joiner_filename = joiner_;
    config.model_config.tokens = tokens_;
    config.model_config.model_type = "nemo_transducer";
    config.model_config.num_threads = 2;
    config.decoding_method = "greedy_search";
    config.script = script;
    sherpa_onnx::OfflineRecognizer recognizer(config);
    auto stream = recognizer.CreateStream();
    stream->AcceptWaveform(wave_->sample_rate, wave_->samples,
                           wave_->num_samples);
    recognizer.DecodeStream(stream.get());
    return stream->GetResult().text;
  }

  std::string dir_;
  std::string encoder_;
  std::string decoder_;
  std::string joiner_;
  std::string tokens_;
  const SherpaOnnxWave *wave_ = nullptr;
  const SherpaOnnxOfflineRecognizer *recognizer_ = nullptr;
};

}  // namespace

TEST_F(CApiScript, AnAlphabetNamedThroughCHearsAsOneNamedInCxx) {
  SherpaOnnxOfflineRecognizerSetScript(recognizer_, "cyrillic");
  std::string cyrillic = Heard();
  ASSERT_FALSE(HasLatinLetter(cyrillic)) << cyrillic;

  SherpaOnnxOfflineRecognizerSetScript(recognizer_, "latin");

  std::string latin = Heard();
  EXPECT_TRUE(HasLatinLetter(latin)) << latin;
  EXPECT_EQ(latin, HeardByCxxNamedAtTheStart("latin"));
}

TEST_F(CApiScript, NoAlphabetLeavesEveryTokenAvailableAgain) {
  std::string before = Heard();
  SherpaOnnxOfflineRecognizerSetScript(recognizer_, "cyrillic");

  SherpaOnnxOfflineRecognizerSetScript(recognizer_, nullptr);

  EXPECT_EQ(Heard(), before);
}
