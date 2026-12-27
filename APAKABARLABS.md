# What apakabarlabs changes in sherpa-onnx

This is apakabarlabs' fork of [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
Our changes live on `keep-to-the-script`, the default branch, and the apps and libraries
of apakabarlabs take sherpa-onnx from builds of that branch only. This fork's `master` is
not kept up: pushing upstream's master here would start upstream's workflows.

## Keeping a NeMo transducer to one alphabet

A multilingual model such as Parakeet TDT v3 keeps one vocabulary for every language it
knows, so nothing in it stops a word of one language from coming back in the letters of
another. On `keep-to-the-script` a NeMo transducer can be told the alphabet the speech is
read in, and its greedy search then takes the best token written in that alphabet.

- `OfflineRecognizerConfig.script` names it: `latin`, `cyrillic`, `greek`, or empty for
  none. The C++, Python, JNI, Java and Kotlin configurations all carry it.
- The C API names it with `SherpaOnnxOfflineRecognizerSetScript` on a created recogniser,
  not with a field of `SherpaOnnxOfflineRecognizerConfig`: the Rust, C#, Dart, Pascal and
  JavaScript bindings copy that struct's layout by hand, and a new field would leave them
  passing a struct shorter than the library reads. The Swift wrapper calls it `setScript(_:)`.
- `token-script.h` decides which alphabet a token is written in. The alphabet tables and
  the rule come from [FluidAudio](https://github.com/FluidInference/FluidAudio), Apache 2.0.
- `OfflineRecognizerTransducerNeMoImpl` turns the alphabet into a mask over the vocabulary
  that the greedy search adds to the scores. A token in angle brackets, such as `<blk>`,
  stays available whatever the alphabet.
- `SetConfig` on a NeMo transducer changes the alphabet of a loaded recogniser: it rebuilds
  the greedy and modified beam search with the new mask and leaves the model and every other setting as
  they are. A caller does not decode while it runs.
- The JNI result carries the log probability of every token (`ysLogProbs`), as the C++,
  Python and C results already did, so an app can report a confidence.

## Offline NeMo features keep the hard log floor

Upstream's #3999 logs offline NeMo mel energies as `log(x + 2^-24)` instead of the hard
floor `log(max(x, FLT_EPSILON))` every other model uses, to match NeMo. It changes only
that: window, framing, mel edge and normalization still differ from NeMo (#4024, which
would have aligned them, was closed unmerged). On `keep-to-the-script` offline NeMo models
keep the hard floor, because the half-aligned features hear worse at ordinary levels:

- on Speak Shakespeare's recordings of all 154 sonnets, 28 words came back not as written
  with #3999 against 9 without, among them a whole line of sonnet 16;
- on learner takes of sonnet 1 at their recorded level, −15 to −27 dBFS RMS, #3999 lost
  words in two lines of seven and gained none;
- #3999 hears better only when the take is 40 dB or more quieter than that, where the hard
  floor returns nothing.

`offline-stream-nemo-log-floor-test` holds it: silence in an offline NeMo stream is logged
at the hard floor. Streaming NeMo models still take upstream's guard (#4283): nothing of
ours runs one, and nothing here has measured them.

## Numbers in guided reading

With a valid phrase hint, NeMo greedy TDT checks a three-frame jump after
a digit or currency sign. It scores the same frame with the updated decoder
state and keeps the frame for another token if a digit or currency sign leads
by at least eight logits before the phrase bonus. The normal frame limit
still applies. Free dictation skips this check.

`expected_phrase_max_skip` caps the TDT duration while a phrase still waits
for its next token, so a jump does not step over a short word before its
token is scored. It is off unless a caller sets it.

`expected_phrase_resync_words` lets a phrase find its place again after the
speech leaves it: a token that starts a word and breaks the match resumes the
phrase after that word, when it lies within that many words of the furthest
match. Without it one misheard piece ends the guidance for the rest of a long
phrase. On One's courses 11, 18 and 29 with 3 words, sherpa refused two fewer
of the learners' own readings, and credited one more reading with a word cut
out, where a trace of the word was left. It is off unless a caller sets it.

Transcript formatting keeps the space before currency signs, including when
a sign falls in an ASCII punctuation range. This keeps the amount separate
from the preceding word.

## Inspecting the final NeMo beam

NeMo modified beam search honors the same `script` mask as greedy search. With
an empty script its token scores are unchanged. A stream may request
`SetOption("return_nbest", "1")`: the C++ result then carries every final beam
path in `nbest`, sorted by accumulated `log_prob` after context finalization.
The score includes blank and TDT duration scores; it is not a normalized
transcript probability. Duplicate paths/texts are retained. Without the option,
`nbest` stays empty; the ordinary best result and its JSON format are unchanged.
The measurement CLI in flowbot (`studio/asr_nbest.cc`) exposes this as JSONL.

## Writing a NeMo transducer optimized on the device

ONNX Runtime prepacks a model's weights for the processor it runs on, and by default it keeps
the packed copy on the heap of every process that loads the model. It can also write the
optimized model with that copy in a file, which a later session maps from disk instead.
Packing depends on the processor's kernels, so the file is written on the device that will
read it.

- The provider config file (`cpu:<file>`) takes `OptimizedModelDirectory=<directory>`. A NeMo
  transducer read from files then writes each of its three models there under its own file
  name, with the weights in `<name>.data`. ONNX Runtime keys still go through
  `SessionConfig.`: `SessionConfig.session.save_external_prepacked_constant_initializers=1`
  puts the packed weights in that file too.
- The written encoder, decoder and joiner are then given as the model like any other. The
  directory must not be the one the models are read from, and the three models need three
  different file names, since each is written under its own.
- A transducer read through a resource manager (Android `AAssetManager`, HarmonyOS
  `NativeResourceManager`) writes nothing and logs that the directory is ignored.
- A directory that does not exist, or cannot be written, stops the recognizer with the
  path it could not write.

`offline-recognizer-transducer-nemo-prepacked-test` writes the Parakeet model this way and
hears `test_wavs/en.wav` with the written model as with the original.

## Packaging

- The Android library ships the ProGuard rule its native code needs: it reads the
  configuration classes and builds the result classes by name over JNI.
- Every build is named after its commit, `<upstream version>.post1+keeptothescript.<commit>`
  (`-keeptothescript.<commit>` where `+` cannot stand), so two builds of the branch never
  answer to one version.
- Apps and the flowbot server take `1.13.8.post1-keeptothescript.a996e5ca`. Do not move
  them to `2.0.3.post1-keeptothescript.b96c4fb4`: on Speak Shakespeare's recordings of
  all 154 sonnets it returned 41 words not as written, against 16 for a996e5ca. A newer
  build replaces a996e5ca only once that check shows it no worse.

## Workflows

- `apakabarlabs-build.yaml` builds, on every push to `keep-to-the-script`, the Android
  library for arm64-v8a and armeabi-v7a, the JVM archives a check on a Mac hears with,
  and Python wheels for Linux and macOS, and leaves them on a release named
  `keep-to-the-script-<commit>`.
- `apakabarlabs-packages.yaml`, dispatched by hand for a commit, puts that release's Android
  library and JVM archives into this repository's GitHub Packages as
  `fm.apakabar:sherpa-onnx`, `fm.apakabar:sherpa-onnx-jvm` and
  `fm.apakabar:sherpa-onnx-native-lib-osx-aarch64`, without building them again, and checks
  that each published POM names its own coordinates.
- `apakabarlabs-follow-upstream.yaml` merges upstream's master into `keep-to-the-script`
  every day, so that upstream moving under our change shows as a failed run. Upstream is
  merged in, never rebased onto: others read the branch.
  - Only the three `apakabarlabs-*` workflows run here. Upstream's push triggers name their
    own branches, and every workflow file upstream adds arrives enabled, so after each
    merge the run disables every other workflow again. GitHub once switched Actions off
    for this fork over the scale of upstream's workflows, and nothing here ran until the
    owner switched them back on.
  - A conflict fails the run; an issue is opened as well when the repository has issues.
  - It pushes with the secret `FOLLOW_UPSTREAM_TOKEN`, a fine-grained token for this
    repository only, with Contents and Workflows read and write: a run's own
    `GITHUB_TOKEN` may not push a commit that changes `.github/workflows`, and upstream
    changes theirs.
  - The token expires on **2027-10-15**; the organisation allows no more than 366 days.
    Before then the owner issues a new one and replaces the secret, or the daily run
    fails on its first push.
  - A push with this token starts `apakabarlabs-build.yaml`, so every day upstream moves
    our branch is built as well.

## Checks

`make test TEST=expected-phrase-test` checks the Parakeet TDT phrase options
without downloading a model. The [offline ASR guide](https://github.com/apakabarlabs/sherpa-onnx/blob/keep-to-the-script/sherpa-onnx/c-api/docs/offline-asr.dox)
shows how to pass multiple variants.

`make test` uses [time-limit](https://github.com/botforge-pro/time-limit)
and also runs `text-utils-test`, `token-script-test`,
`offline-stream-nemo-log-floor-test`, `offline-recognizer-transducer-nemo-prepacked-test`,
`offline-recognizer-transducer-nemo-script-test`
and `c-api-script-test`, which hear the English recording that comes with
`sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`. It fetches that model unless
`MODEL` names an unpacked copy.
