# The checks of what keep-to-the-script adds to upstream; see APAKABARLABS.md.
#
# The NeMo transducer test hears a real recording, so it needs the model sherpa-onnx
# publishes as sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8. `make test` fetches it into
# the build directory; MODEL names a copy unpacked elsewhere instead.

BUILD ?= build
PARAKEET := sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
MODEL ?= $(BUILD)/models/$(PARAKEET)
MODEL_TESTS := offline-recognizer-transducer-nemo-script-test offline-recognizer-transducer-nemo-prepacked-test c-api-script-test
TESTS := expected-phrase-test text-utils-test token-script-test offline-stream-nemo-log-floor-test $(MODEL_TESTS)
SELECTED := $(if $(TEST),$(basename $(notdir $(TEST))),$(TESTS))
ifneq ($(filter-out $(TESTS),$(SELECTED)),)
$(error Unknown test in $(SELECTED))
endif

.PHONY: test test-run test-build configure lint cpplint model

test:
	time-limit 560 $(MAKE) test-run

configure:
	cmake -S . -B $(BUILD) -D SHERPA_ONNX_ENABLE_TESTS=ON -D CMAKE_BUILD_TYPE=Release -D BUILD_SHARED_LIBS=ON \
		-D CMAKE_EXPORT_COMPILE_COMMANDS=ON -D SHERPA_ONNX_TIDY_SHARD="$(TIDY_SHARD)"

test-build: configure
	cmake --build $(BUILD) --target $(SELECTED) -j $$(( ($$(getconf _NPROCESSORS_ONLN) + 1) / 2 ))

test-run: test-build $(if $(filter $(MODEL_TESTS),$(SELECTED)),model)
	@set -e; for name in $(SELECTED); do \
		SHERPA_ONNX_NEMO_TRANSDUCER_DIR="$(abspath $(MODEL))" \
			ctest --test-dir $(BUILD) --output-on-failure --no-tests=error -R "^$$name\$$"; \
	done

cpplint:
	./scripts/check_style_cpplint.sh 1

lint: cpplint configure
	cmake --build $(BUILD) --target check

model:
	@test -f "$(MODEL)/tokens.txt" || { \
		mkdir -p "$(BUILD)/models" && \
		curl -L --fail --show-error \
			https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$(PARAKEET).tar.bz2 \
			-o "$(BUILD)/models/$(PARAKEET).tar.bz2" && \
		tar xjf "$(BUILD)/models/$(PARAKEET).tar.bz2" -C "$(BUILD)/models" && \
		rm "$(BUILD)/models/$(PARAKEET).tar.bz2"; }
	@test -f "$(MODEL)/test_wavs/en.wav" || { echo "$(MODEL) has no test_wavs/en.wav" >&2; exit 1; }
