// sherpa-onnx/csrc/offline-recognizer-transducer-nemo-prepacked-test.cc
//
// Copyright (c)  2026  Apakabarlabs

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace sherpa_onnx {

namespace {

// The directory sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 unpacks to, with the
// English recording that comes with it in test_wavs.
constexpr const char *kModelDirectory = "SHERPA_ONNX_NEMO_TRANSDUCER_DIR";

const char *const kParts[] = {"encoder.int8.onnx", "decoder.int8.onnx",
                              "joiner.int8.onnx"};

OfflineRecognizerConfig Config(const std::string &models,
                               const std::string &tokens,
                               const std::string &provider) {
  OfflineRecognizerConfig config;
  config.model_config.transducer.encoder_filename =
      models + "/encoder.int8.onnx";
  config.model_config.transducer.decoder_filename =
      models + "/decoder.int8.onnx";
  config.model_config.transducer.joiner_filename = models + "/joiner.int8.onnx";
  config.model_config.tokens = tokens + "/tokens.txt";
  config.model_config.model_type = "nemo_transducer";
  config.model_config.num_threads = 2;
  config.model_config.provider = provider;
  config.decoding_method = "greedy_search";
  return config;
}

class NeMoTransducerPrepacked : public ::testing::Test {
 protected:
  void SetUp() override {
    const char *dir = std::getenv(kModelDirectory);
    ASSERT_NE(dir, nullptr) << "set " << kModelDirectory
                            << " to an unpacked "
                               "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
    dir_ = dir;
    bool ok = false;
    samples_ = ReadWave(dir_ + "/test_wavs/en.wav", &rate_, &ok);
    ASSERT_TRUE(ok) << "could not read " << dir_ << "/test_wavs/en.wav";

    work_ = std::filesystem::temp_directory_path() /
            ("sherpa-onnx-prepacked-" + std::to_string(::getpid()));
    std::filesystem::remove_all(work_);
    std::filesystem::create_directories(work_ / "optimized");
  }

  void TearDown() override { std::filesystem::remove_all(work_); }

  std::string Heard(const OfflineRecognizerConfig &config) const {
    OfflineRecognizer recognizer(config);
    auto stream = recognizer.CreateStream();
    stream->AcceptWaveform(rate_, samples_.data(), samples_.size());
    recognizer.DecodeStream(stream.get());
    return stream->GetResult().text;
  }

  std::string ProviderWriting(const std::string &directory) const {
    std::string path = (work_ / "provider.cfg").string();
    std::ofstream os(path);
    os << "OptimizedModelDirectory=" << directory << "\n"
       << "SessionConfig.session.save_external_prepacked_constant_initializers"
          "=1\n";
    return "cpu:" + path;
  }

  std::string dir_;
  std::filesystem::path work_;
  std::vector<float> samples_;
  int32_t rate_ = 0;
};

}  // namespace

TEST(NeMoTransducerOptimizedDirectory, IsReadFromTheProviderConfig) {
  std::string path = (std::filesystem::temp_directory_path() /
                      ("sherpa-onnx-provider-" + std::to_string(::getpid())))
                         .string();
  {
    std::ofstream os(path);
    os << "OptimizedModelDirectory=/some/where\n";
  }

  EXPECT_EQ(GetOptimizedModelDirectory("cpu"), "");
  EXPECT_EQ(GetOptimizedModelDirectory("cpu:" + path), "/some/where");

  std::filesystem::remove(path);
}

TEST_F(NeMoTransducerPrepacked, TheSourceDirectoryWrittenOtherwiseIsRefused) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH_IF_SUPPORTED(
      Heard(Config(dir_, dir_, ProviderWriting(dir_ + "/."))), "holds");
}

TEST_F(NeMoTransducerPrepacked, AMissingDirectoryStopsWithItsPath) {
  std::string missing = (work_ / "missing").string();
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH_IF_SUPPORTED(Heard(Config(dir_, dir_, ProviderWriting(missing))),
                            "missing");
}

TEST_F(NeMoTransducerPrepacked, TheWrittenModelHearsAsTheOriginal) {
  std::string original = Heard(Config(dir_, dir_, "cpu"));
  ASSERT_FALSE(original.empty());

  std::string optimized = (work_ / "optimized").string();
  EXPECT_EQ(Heard(Config(dir_, dir_, ProviderWriting(optimized))), original);

  for (const char *part : kParts) {
    EXPECT_TRUE(std::filesystem::exists(work_ / "optimized" / part)) << part;
    EXPECT_TRUE(std::filesystem::exists(work_ / "optimized" /
                                        (std::string(part) + ".data")))
        << part;
  }

  EXPECT_EQ(Heard(Config(optimized, dir_, "cpu")), original);
}

}  // namespace sherpa_onnx
