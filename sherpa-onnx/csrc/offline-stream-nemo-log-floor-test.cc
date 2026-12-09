// sherpa-onnx/csrc/offline-stream-nemo-log-floor-test.cc
//
// Copyright (c)  2026  Apakabarlabs

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/offline-stream.h"

namespace sherpa_onnx {

namespace {

constexpr int32_t kRate = 16000;
constexpr int32_t kSecondFrames = 100;

std::vector<float> SilenceThenQuietThenLoudTone() {
  std::vector<float> samples(3 * kRate, 0.0f);
  const float levels[] = {0.05f, 0.4f};
  for (int32_t part = 0; part != 2; ++part) {
    for (int32_t i = 0; i != kRate; ++i) {
      samples[(part + 1) * kRate + i] =
          levels[part] * std::sin(2 * M_PI * 1000 * i / kRate);
    }
  }
  return samples;
}

FeatureExtractorConfig Config(const std::string &nemo_normalize_type) {
  FeatureExtractorConfig config;
  config.feature_dim = 80;
  config.dither = 0;
  config.nemo_normalize_type = nemo_normalize_type;
  return config;
}

std::vector<float> Frames(const FeatureExtractorConfig &config,
                          const std::vector<float> &samples) {
  OfflineStream stream(config);
  stream.AcceptWaveform(kRate, samples.data(), samples.size());
  return stream.GetFrames();
}

}  // namespace

TEST(OfflineStreamNeMo, SilenceIsLoggedAtTheHardFloorOtherModelsUse) {
  const auto samples = SilenceThenQuietThenLoudTone();
  const auto raw = Frames(Config(""), samples);
  const auto normalized = Frames(Config("per_feature"), samples);
  ASSERT_EQ(raw.size(), normalized.size());

  const int32_t dim = 80;
  const int32_t silent = kSecondFrames / 2;
  const int32_t quiet = silent + kSecondFrames;
  const int32_t loud = quiet + kSecondFrames;

  int32_t bin = 0;
  for (int32_t b = 0; b != dim; ++b) {
    if (raw[loud * dim + b] > raw[loud * dim + bin]) bin = b;
  }

  const float floor = std::log(std::numeric_limits<float>::epsilon());
  ASSERT_FLOAT_EQ(raw[silent * dim + bin], floor);

  auto Ratio = [&](const std::vector<float> &f, float silence) {
    return (f[quiet * dim + bin] - silence) / (f[loud * dim + bin] - silence);
  };
  const float hard = Ratio(raw, floor);
  const float additive =
      Ratio(raw, std::log(std::numeric_limits<float>::epsilon() / 2));
  ASSERT_GT(std::abs(hard - additive), 1e-3f);

  EXPECT_NEAR(Ratio(normalized, normalized[silent * dim + bin]), hard, 1e-4f);
}

}  // namespace sherpa_onnx
