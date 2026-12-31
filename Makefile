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

# The Python wheel our projects install, built as the release builds it: split, so the wheel
# holds the bindings alone and sherpa-onnx-core the libraries, for WHEEL_PYTHON, from a venv of
# its own under BUILD. setup.py builds under ./build whatever BUILD says, packs what an earlier
# build left in build/lib.* and copies its module from build/temp.*, and a CMake cache keeps the
# interpreter it first found, so all of them go first. pybind11 finds Python by
# Python_EXECUTABLE, not by the PYTHON_EXECUTABLE setup.py passes, and would otherwise take the
# newest one on the machine.
# On a Mac the wheel is for this Mac's architecture and for macOS WHEEL_MACOS on, as
# sherpa-onnx-core's libraries are. Both are named outright: setuptools tags a wheel with the
# macOS the interpreter was built for, and Homebrew builds it for the newest, so a wheel tagged
# that way would not install on a Mac a version behind; and CMakeLists.txt sets its own target.
WHEEL_PYTHON ?= python3.12
WHEEL_VENV := $(BUILD)/wheel-venv
WHEEL_MACOS ?= 11.0
WHEEL_JOBS ?= $(shell echo $$(( $$(sysctl -n hw.ncpu 2>/dev/null || nproc) * 4 / 5 )))
LOCAL_VERSION ?= .post1+keeptothescript.$(shell git rev-parse HEAD | cut -c1-8)
ifeq ($(shell uname -s),Darwin)
WHEEL_PLATFORM := macosx_$(subst .,_,$(WHEEL_MACOS))_$(shell uname -m)
WHEEL_TARGET := -DCMAKE_OSX_DEPLOYMENT_TARGET=$(WHEEL_MACOS)
WHEEL_PLAT_NAME := --plat-name $(WHEEL_PLATFORM)
endif

.PHONY: test test-run test-build configure lint cpplint model wheel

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

wheel:
	@test -z "$$(git status --porcelain -- sherpa-onnx cmake CMakeLists.txt setup.py)" || \
		{ git status --short -- sherpa-onnx cmake CMakeLists.txt setup.py; \
		  echo 'the wheel would carry the name of $(LOCAL_VERSION) without being it. An interrupted build' \
		       'leaves a __version__ line in sherpa-onnx/python/sherpa_onnx/__init__.py.'; exit 1; }
	$(WHEEL_PYTHON) -m venv $(WHEEL_VENV)
	$(WHEEL_VENV)/bin/python -m pip install --quiet --upgrade pip setuptools wheel
	rm -rf build/lib.* build/bdist.* build/temp.*/CMakeCache.txt build/temp.*/lib/_sherpa_onnx.* dist
	SHERPA_ONNX_SPLIT_PYTHON_PACKAGE=1 SHERPA_ONNX_LOCAL_VERSION='$(LOCAL_VERSION)' SHERPA_ONNX_MAKE_ARGS=-j$(WHEEL_JOBS) \
		SHERPA_ONNX_CMAKE_ARGS='-DCMAKE_BUILD_TYPE=Release $(WHEEL_TARGET) -DPython_EXECUTABLE=$(abspath $(WHEEL_VENV))/bin/python' \
		$(WHEEL_VENV)/bin/python setup.py bdist_wheel $(WHEEL_PLAT_NAME)
	@ls dist/*$(WHEEL_PLATFORM).whl
