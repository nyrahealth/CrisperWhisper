# CrisperWhisper Documentation

Complete reference for the `crisperwhisper` package. New here? Start with
the [README](README.md) for a quick overview and quickstart, or the
[release post](https://www.nyra-labs.com/crisperwhisper) for what
CrisperWhisper 2.0 is and how it performs.

CrisperWhisper is fast, accurate speech recognition with verbatim
transcription support. It runs on two interchangeable backends: a custom
[CTranslate2](https://github.com/nyrahealth/CTranslate2) fork (fast, with
speculative decoding) or pure HuggingFace Transformers (portable torch).

## Models

CrisperWhisper 2.0 ships in four sizes. Everywhere a model id is
expected, the bare size name works as shorthand
(`CrisperWhisperModel("turbo")`); the default is **large**.

| Model | HuggingFace ID | Notes |
|-------|---------------|-------|
| **large** (default) | `nyralabs/CrisperWhisper2.0_large` | Best open quality |
| **turbo** | `nyralabs/CrisperWhisper2.0_turbo` | Fastest large-quality option (4 decoder layers); also the recommended speculative draft for `large` |
| **medium** | `nyralabs/CrisperWhisper2.0_medium` | |
| **small** | `nyralabs/CrisperWhisper2.0_small` | Smallest; useful as a speculative draft |
| **large_pro** / **turbo_pro** / **medium_pro** / **small_pro** | `nyralabs/CrisperWhisper2.0_<size>_pro` | Pro: Nyra's best models, with improved performance, hotword boosting, trained on additional proprietary data; commercial license only |
| CrisperWhisper (v1) | `nyrahealth/CrisperWhisper` | Verbatim only, HuggingFace Transformers backend (deprecated) |

All sizes support verbatim + intended modes, verbatimize, longform, word
timings, word confidence, and speculative decoding (ct2 backend).
Hotword boosting is a Pro-model feature.

The standard models are released under a
[non-commercial research license](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md)
and are available for commercial licensing; the Pro models are available
under commercial license only ([contact](https://www.nyra-labs.com/crisperwhisper)).
The inference code in this repository is MIT (see [License](#license)).

## Backends

CrisperWhisper 2 runs on either backend; pick at install time and/or with
the `backend=` argument.

| Capability | `ct2` (CTranslate2) | `transformers` |
|------------|:-------------------:|:--------------:|
| Verbatim / intended modes, hotwords (Pro), verbatimize | yes | yes |
| Word-level timestamps (Viterbi on cross-attention) | yes | yes |
| Word / token confidence (`word_confidence=True`) | yes | yes |
| Longform (continuation + LCS strategies) | yes | yes |
| Hallucination mitigation (rewind/escape repair) | yes | yes |
| Dual-mode (verbatim+intended in one batched pass) | yes | no |
| Speculative decoding | yes | no |
| HF -> CT2 weight conversion | yes | n/a |
| Relative speed | ~4-5x | 1x (baseline) |

Both backends run the *same* timing, longform and hallucination-repair
algorithms.  The `transformers` backend recovers cross-attention for word
timing with eager attention (`output_attentions`), so it loads the model
with `attn_implementation="eager"` (SDPA / flash attention do not expose
attention weights).

## Performance

> Deep dive: [Measuring verbatimness: the Nyra Verbatim Speech Benchmark](https://www.nyra-labs.com/research/nyra-verbatim-speech-benchmark)

Benchmarked on NVIDIA L40 GPU, float16 precision, 30-second German
parliamentary speech (Bundestag):

| Backend | RTF | Speedup |
|---------|-----|---------|
| HuggingFace Transformers (fp16) | 0.091 | 1.0x |
| CrisperWhisper 2 (CTranslate2) | 0.023 | **3.9x** |
| CrisperWhisper 2 + Speculative Decoding | 0.018 | **5.3x** |

RTF = processing time / audio duration. Lower is better.

## Installation

The core package installs **no inference backend**. Choose one (or both)
via extras:

```bash
pip install crisperwhisper[ct2]            # CTranslate2 (fast, speculative decoding)
pip install crisperwhisper[transformers]   # pure torch + HuggingFace Transformers
pip install crisperwhisper[align]          # + nyra forced aligner (timing_method="forced_aligner")
pip install crisperwhisper[all]            # both backends + forced aligner
```

`[align]` pulls in `nyra-forced-aligner` (torch-based; English for now) for
the most precise word timings; see
[Timing method](#timing-method-attention-vs-forced-aligner). Combine it with
either backend, e.g. `crisperwhisper[ct2,align]`.

`[ct2]` pulls in `ctranslate2-crisperwhisper`, a drop-in replacement for
CTranslate2 with speculative-decoding APIs.  `[transformers]` pulls in
`torch` + `transformers`.

`[ct2]` GPU support needs only an NVIDIA driver: the CUDA userspace
libraries (cuBLAS 12) arrive via pip and are loaded automatically; no
system CUDA installation or `LD_LIBRARY_PATH` setup. Wheels are Linux
x86_64; on other platforms use `[transformers]`. Do **not** install
`faster-whisper` (or upstream `ctranslate2`) alongside `[ct2]`: upstream
ctranslate2 overwrites the fork's files in site-packages.

The `[transformers]` extra requires `torch>=2.4` (current `transformers`
releases refuse older torch at runtime). On platforms without torch 2.4
wheels (notably Intel Macs, where torch stopped at 2.2), install the core
package with a hand-picked older pair instead; the backend itself works
with any `transformers>=4.40` and its matching torch:

```bash
pip install crisperwhisper "transformers==4.49.*" "torch==2.2.*"
```

For first-time model conversion from HuggingFace format to CT2:

```bash
pip install crisperwhisper[convert]
```

### Docker

```bash
docker run --gpus all nyrahealth/crisperwhisper \
  transcribe audio.wav --language en --mode verbatim
```

## Quick Start

### CrisperWhisper 2 (recommended)

```python
from crisperwhisper import CrisperWhisperModel

# Defaults to nyralabs/CrisperWhisper2.0_large;
# backend="auto" prefers ct2 when installed, else transformers
model = CrisperWhisperModel()

result = model.transcribe("audio.wav", language="en")
print(result.text)

# Or pick a size by shorthand:
model = CrisperWhisperModel("turbo")
```

### Choosing a backend

```python
# Force CTranslate2 (fast, supports speculative decoding)
model = CrisperWhisperModel("large", backend="ct2")

# Force pure-torch Transformers (no speculative decoding)
model = CrisperWhisperModel("large", backend="transformers")

# Word timings, confidences, longform and hallucination repair all
# work the same on either backend:
result = model.transcribe("audio.wav", word_confidence=True)
print(model.backend, [(w.word, w.start, w.end, w.probability)
                      for w in result.words][:5])
```

### With Speculative Decoding (1.3-1.4x faster, ct2 only)

```python
model = CrisperWhisperModel(
    "large",
    backend="ct2",
    draft_model="turbo",
)

result = model.transcribe("audio.wav", speculative_decoding=True)
```

By default `K` (tokens drafted per round) self-tunes to the audio
(`speculative_k="auto"`); see [Speculative Decoding](#speculative-decoding-ct2-backend-only)
for fixed-K and tuning options. Speculative decoding requires the `ct2`
backend; requesting it on the `transformers` backend emits a warning and
falls back to normal decoding.

### CrisperWhisper v1 (legacy, deprecated)

The original `nyrahealth/CrisperWhisper` is a plain Whisper model with a
changed tokenizer (one explicit space token for sharper word timing).  It
is still supported (on the `transformers` backend, reusing the same
Viterbi timing and hallucination-repair code as v2) but emits a
`DeprecationWarning` on load.  Requires the `[transformers]` extra.

```python
model = CrisperWhisperModel("nyrahealth/CrisperWhisper")  # DeprecationWarning
result = model.transcribe("audio.wav", word_timestamps=True)
for w in result.words:
    print(w.word, w.start, w.end)
```

Differences from v2:

- **Verbatim only**: no intended mode, hotwords, verbatimize, or
  speculative decoding (each ignored with a warning).
- **Word timings** use the explicit space token's cross-attention as the
  pause signal (`blank_source="space"`) instead of mel energy; the model's
  own `generation_config` alignment heads are used by default.
- **No context-aware longform**: audio longer than 30s is transcribed as
  independent 30s windows (a warning is emitted).  Use CrisperWhisper 2 for
  seamless longform.

## Features

### Transcription Modes

> Deep dive: [How we unlocked multilingual style-controlled transcription at scale](https://www.nyra-labs.com/research/multilingual-style-control)

CrisperWhisper 2 transcribes in two styles that differ **only** by the
decoder prompt prefix (the encoder output is identical):

```python
# Verbatim: preserves disfluencies, stutters, filler words ([UH], [UM])
result = model.transcribe("audio.wav", mode="verbatim")

# Intended: clean, fluent transcript
result = model.transcribe("audio.wav", mode="intended")
```

Pick the path that matches what you need:

| You want… | Call | Cost |
|-----------|------|------|
| **Intended only** | `transcribe(..., mode="intended")` | 1 decode |
| **Verbatim only** | `transcribe(..., mode="verbatim")` (default) | 1 decode |
| **Both at once** | `transcribe_dual(...)` | **~1 decode** (both modes batched) |

#### Both modes at once (transcribe_dual, ct2 only)

Because verbatim and intended share the same encoder output and differ
only by the prompt prefix, both can be decoded **together in a single
batched decoder pass**: the encoder runs once and each mode is a row in a
batch-2 greedy decode that runs in lockstep. The expensive autoregressive
decode happens once, so the second transcript is almost free.

```python
verbatim, intended = model.transcribe_dual(
    "audio.wav",
    language="en",
    modes=("verbatim", "intended"),   # default; order = output order
    word_timestamps=True,             # captured inline for each mode
    word_confidence=True,             # same pass; per-word probabilities
)

print(verbatim.text)
print(intended.text)
for w in verbatim.words:
    print(f"{w.start:6.2f} - {w.end:6.2f}  {w.word}  p={w.probability:.3f}")
```

`transcribe_dual` returns one `TranscriptionResult` per requested mode, in
the order given. It supports everything `transcribe` does: `hotwords`,
`word_timestamps` (cross-attention captured inline during the shared pass,
no extra forward), `word_confidence` (token log-probs from the same
batched decode), per-row `hallucination_mitigation`, and longform
(`longform_strategy="continuation"` only). It is roughly **1.9x faster
than two separate `transcribe` calls** (measured ~1.86-1.90x on short and
longform audio; the GPU has ~96% idle decode compute at batch=1, so the
second row costs only ~4% more wall time).

Requirements: the `ct2` backend and a CrisperWhisper 2 model. On the
`transformers` backend or a v1 model it raises `NotImplementedError`; for
longform, only `longform_strategy="continuation"` is accepted.

#### ⚠️ Exactness caveat (fp16 batched-GEMM rounding)

Each row of `transcribe_dual` is *mathematically* identical to the
corresponding standalone `transcribe(mode=...)` call, but **not always
bit-identical** in float16:

- **Short audio (≤30 s): bit-identical.** Both text and word timings match
  per-mode `transcribe()` exactly.
- **Longform (>30 s): rare borderline divergence.** Batching two rows
  through one GEMM rounds differently from a batch-of-one at the ULP
  level. That can flip a *near-tie* token (e.g. drop an "and", swap a
  comma for a period), and because longform feeds each chunk's text back
  as the next chunk's continuation context, such a flip can additionally
  nudge a downstream chunk. In practice this is rare and confined to
  borderline tokens/timings, but if you need byte-for-byte parity with
  `transcribe()` on long audio, run the modes separately.

This is purely a floating-point batching artefact; it is **not** caused by
hallucination repair, which still runs per row (a row that loops falls back
to the exact same single-mode rewind-and-escape repair, so repaired rows
are identical to `transcribe()`). Use `compute_type` higher than `float16`
if you need tighter parity, at a speed cost.

### Hotwords (Pro models only)

Guide the model with domain-specific vocabulary. Hotword boosting is
trained into the **Pro models** only. Do not pass `hotwords` to the
standard models: they were never trained with hotword prompts, so it can
degrade transcription; the package raises a `UserWarning` if you do.
Pro models are available under commercial license
([get in touch](https://www.nyra-labs.com/crisperwhisper)).

```python
model = CrisperWhisperModel("large_pro")
result = model.transcribe("audio.wav", hotwords=["HIPAA", "myocardial", "tachycardia"])
```

### Suppress Tokens

Token suppression works identically on both backends and on every decode
path (greedy, hallucination repair, speculative decoding, temperature
fallback):

- **Default**: the model's `generation_config.suppress_tokens` list is
  applied.  On the `ct2` backend the converter copies
  `generation_config.json` into the converted model directory, so the same
  list drives both backends.
- **Per call**: pass `suppress_tokens=[...]` to `transcribe()` /
  `transcribe_dual()` / `verbatimize()` to override the default for that
  call.  An explicit empty list `[]` disables suppression entirely.
- Negative ids (the HF `-1` "default set" sentinel) are filtered out; pass
  explicit token ids.

```python
# Default: generation_config.suppress_tokens applies.
result = model.transcribe("audio.wav")

# Override per call:
result = model.transcribe("audio.wav", suppress_tokens=[220, 50257])

# Disable suppression entirely:
result = model.transcribe("audio.wav", suppress_tokens=[])
```

Note on the first decoded token: both backends intentionally decode with
begin-of-sequence suppression **disabled** (CT2 `suppress_blank=False`;
the transformers backend clears `begin_suppress_tokens`), so the model may
legitimately emit an empty transcript on silence.  This matches how the
CrisperWhisper 2 models were evaluated.

### Word-Level Timestamps

> Deep dive: [Turning emergent cross-attention into a precise aligner](https://www.nyra-labs.com/research/attention-to-aligner)

Pass `word_timestamps=True` to get a per-word `(start, end)` timeline
alongside the transcript:

```python
result = model.transcribe("audio.wav", word_timestamps=True)

print(result.text)
for w in result.words:
    print(f"{w.start:6.2f} - {w.end:6.2f}  {w.word}")
```

Under the hood this enables CrisperWhisper-style cross-attention
extraction in the CTranslate2 backend, then runs a Viterbi alignment
(with mel-energy-derived blank states) to convert the per-token
attention into word-level start/end seconds.  Works with all
transcription modes (`verbatim` / `intended` / hotwords), with
hallucination repair, and across continuation longform, where chunk-local
timings are mapped to global audio seconds and a seam-monotonization
pass keeps word starts from ever going backwards across chunk
boundaries.

```python
# Verbatim mode + hotwords (Pro model) + word timestamps
result = model.transcribe(
    "interview.wav",
    mode="verbatim",
    hotwords=["HIPAA", "tachycardia"],
    word_timestamps=True,
)

# Longform (>30s) with global timestamps
result = model.transcribe(
    "podcast.wav",
    longform_strategy="continuation",
    word_timestamps=True,
)
```

Notes:

* Cross-attention is captured inside the CTranslate2 thread-pool job
  itself, so the decoder runs as a single C++ loop and the captured
  rows are concatenated + head-averaged on the device and transferred
  in **one** bulk PCIe copy at the end.  Viterbi alignment is
  vectorised over states.  Net result: word timestamps add **no
  measurable wall-time overhead** versus `word_timestamps=False` on
  both short-form (≤30 s) and longform (60 s+) audio.
* By default the alignment heads come from the model's `config.json`
  (copied from the HuggingFace `generation_config`).  Override with
  `alignment_heads=[(layer, head), ...]` if you have a custom selection.
* `word_timestamps=True` **is** now supported together with
  `speculative_decoding=True` (see below).
* `word_timestamps=True` works with **every** `longform_strategy`.  The
  LCS-stitched strategies (`chunked_lcs`, `token_lcs`) recover each
  chunk's cross-attention with one teacher-forced pass -- the generated
  tokens (and therefore the transcript) are identical to
  `word_timestamps=False` -- then carry the per-chunk Viterbi timings
  through the stitch (`chunked_lcs`: the LCS stitch operates on the
  timestamped words; `token_lcs`: the token merge tracks per-token
  chunk provenance and each merged word takes its timing from its
  source chunk).  All strategies finish with the same seam
  monotonisation pass.

#### Word timestamps + speculative decoding

When both are enabled, cross-attention is captured from **both** models
(Option B):

* accepted **draft** tokens keep the **draft model's** cross-attention
  (captured for free while drafting, via
  `forward_step_greedy_with_attention`);
* the always-verified token and any verifier **corrections** keep the
  **main model's** cross-attention (captured in the same batched verify
  pass via the new `forward_batch_with_attention` primitive, with no extra
  forward compute);
* **rejected** draft tokens never contribute a row, so the attention
  matrix stays exactly 1-to-1 with the emitted tokens even across
  speculative rollbacks (`truncate_to_step` trims the cached attention
  consistently).

```python
model = CrisperWhisperModel(
    "large",
    draft_model="turbo",
)
result = model.transcribe(
    "audio.wav",
    speculative_decoding=True,
    word_timestamps=True,   # emits a UserWarning (see note)
)
```

Because two models' alignment heads are mixed (and the draft model's
heads are usually less timing-accurate than the main model's), this path
emits a `UserWarning`.  Word **content** and ordering are unaffected
(speculative decoding is output-preserving in strict mode); only the
fine-grained start/end of words that came from accepted draft tokens may
be marginally less precise.  Disable speculative decoding for the most
accurate timings.

**Hallucination repair** works in this mode too: after the speculative
pass, repetition loops are detected (`find_token_loop`) and the tail is
re-decoded on the **main** model with the loop-starter banned (the same
machinery as the non-speculative `generate_with_repair_and_attention`
path).  Rewound tokens' attention rows are dropped and the re-decoded
tail carries main-model rows, so the 1-to-1 token↔row invariant is
preserved.

### Word / token confidence

Pass `word_confidence=True` (implies `word_timestamps=True`) to attach a
probability to every word, plus the per-token values that word was built
from. Same flag on both backends, and on `transcribe_dual` /
`verbatimize`.

```python
result = model.transcribe("audio.wav", word_confidence=True)

for w in result.words:
    print(f"{w.start:6.2f}-{w.end:6.2f}  {w.word}  p={w.probability:.3f}")
    for t in w.tokens:
        print(f"    {t.token!r}  id={t.token_id}  p={t.probability:.3f}")
```

`w.probability` is the **mean** of that word's token probabilities
(length-fair across BPE splits; the same aggregation faster-whisper
uses). The product of `t.probability` is the joint probability of the
word's tokens if you want it. Special tokens (EOT, …) are excluded from
the average.

Each `t.probability` is `exp(log_softmax(raw_logits)[token_id])` at the
decode step that produced the token: full-vocabulary softmax of the
**raw** logits, before `suppress_tokens` or repair bans. That matches a
teacher-forced forward over the same ids.

On `ct2` (`ctranslate2-crisperwhisper>=4.7.1.post4`) the values are
captured inline in the greedy loop — one extra log-softmax reduction per
step on the device, then `len(ids)` floats copied out with the segment.
The transformers backend reads `generate(output_logits=True)`. When the
library replaces ids (coverage fallback, early-EOT recovery, speculative
draft tokens) those replacement ids are scored with one teacher-forced
pass.

Notes:

* v1 models: not supported (`word_confidence=True` warns and is ignored).
* Longform: `longform_strategy="continuation"` only. Other strategies
  warn and skip the scores (timestamps still work).
* Speculative decoding: accepted draft tokens have no main-model logits,
  so the whole sequence is teacher-forced on the verifier.

### Timing method: attention vs. forced aligner

Word timings come from one of two methods, chosen per call with
`timing_method` on `transcribe()`, `transcribe_dual()`, `verbatimize()` and
`forced_align()`:

| `timing_method` | How | Languages |
|---|---|---|
| `"attention"` (default) | Supervised cross-attention + Viterbi over the model's own decode; no extra model, no measurable overhead on ct2 | all |
| `"forced_aligner"` | The transcript is force-aligned to the audio by the [nyra forced aligner](https://github.com/nyrahealth/nyra-forced-aligner) (WavLM + HMM); tighter boundaries, plus timing confidence, word kind and phones | English (more languages coming soon) |

```python
result = model.transcribe("audio.wav", timing_method="forced_aligner")
result.timing_method      # "forced_aligner"
for w in result.words:
    print(f"{w.start:6.2f}-{w.end:6.2f} {w.word:12} {w.kind:7} "
          f"timing_conf={w.timing_confidence:.2f}")
```

The output format does not change: `result.words` is the same list of
`WordTimestamp` with the same words as the attention method (one entry per
transcribed word, `probability`/`tokens` kept with `word_confidence=True`).
The forced aligner replaces `start`/`end` and fills three extra fields:

* `timing_confidence: float` (0..1): how well the audio under the word fits
  it. Low values point at transcript errors and words displaced by them.
  This is separate from `probability`, which is the ASR model's confidence
  in the word itself.
* `kind: str`: `"word"`, `"filler"` (`[UM]`, `[UH]`), `"sound"`
  (`[laughter]`, ...) or `"cutoff"` (`"th-"`)
* `phones: list[PhoneTimestamp]`: phone-level `(phone, start, end)`

`"forced_aligner"` implies `word_timestamps=True`.

Fallbacks: the attention timings are always computed first, so nothing is
lost:

* **Unsupported language:** a `UserWarning`, and the words keep their
  attention timings (`result.timing_method == "attention"`).
* **Words the aligner cannot pronounce** (for example a bare symbol): these
  keep their attention timing, clamped between their re-timed neighbours,
  with `timing_confidence=None`.
* **The alignment fails as a whole:** a `UserWarning`, and all words keep
  their attention timings.

It needs the `[align]` extra (`pip install "crisperwhisper[align]"`);
without it, `timing_method="forced_aligner"` raises an `ImportError` that
names the install command. The aligner models load from the Hugging Face Hub on first use
(`nyralabs/nyra_forced_aligner_en`, noise-robust
`nyralabs/nyra_forced_aligner_en_pro`) and are cached on the model. To
configure the aligner, or share one between models, pass your own:

```python
from crisperwhisper import CrisperWhisperModel, ForcedAligner

aligner = ForcedAligner(pro=True)              # noisy audio
# ForcedAligner(model="org/repo" or "/local/dir", device="cuda", precision="fp16")
model = CrisperWhisperModel("large", forced_aligner=aligner)
```

`ForcedAligner` also works on its own, with no ASR model loaded, to align a
transcript you already have (any length):

```python
result = ForcedAligner().align("audio.wav", "so I [UM] went there", language="en")
```

**How it works.** The forced aligner must explain every frame of audio with
the transcript's words or silence. Words next to audio the transcript
leaves out (an untranscribed second speaker, noise) can be pulled onto that
audio. When the transcript may be incomplete, check `timing_confidence`,
and words with an unusually long span.

**Faster on long audio (optional).** By default the whole file is aligned
in one pass, which gives the most precise timings.
`ForcedAligner(segment_gap=5.0)` instead splits the transcript wherever
attention sees a pause longer than 5 s, and aligns each segment only
against its own stretch of audio (`segment_pad`, default 0.5 s, either
side, never past the middle of the pause). A segment that fails to align
keeps its attention timings, with a warning. On long recordings with many
pauses (interviews, meetings) this roughly halves the alignment time, at
slightly lower precision. The standalone `ForcedAligner.align` always
aligns in one pass.

### Verbatimize

> Deep dive: [Closing the verbatim data gap with Verbatimize](https://www.nyra-labs.com/research/verbatimize)

Transform a clean transcript into verbatim form using audio context:

```python
result = model.verbatimize("audio.wav", transcript="the patient has chest pain")

# Word timings + confidences, same flags as transcribe()
result = model.verbatimize(
    "audio.wav", "the patient has chest pain", word_confidence=True,
)
```

### Forced Alignment

Align a **known transcript** to audio to get word-level timestamps for that
exact text. Works on **every backend** (ct2, transformers, legacy v1) and any
audio length.

```python
result = model.forced_align("audio.wav", "the exact words that were spoken")
for w in result.words:
    print(w.word, w.start, w.end)

# English: align directly with the nyra forced aligner (no transcription pass)
result = model.forced_align("audio.wav", text, timing_method="forced_aligner")
```

With `timing_method="forced_aligner"` the text goes straight to
[`ForcedAligner.align`](#timing-method-attention-vs-forced-aligner). Tokens
the aligner cannot pronounce (bare punctuation, symbols) are left out of
`words`. Other languages raise a `UserWarning` and use the attention method
below.

Provide naturally-cased, punctuated text (the model was trained on regular
transcriptions); for v2, verbatim-style text aligns most closely.

#### How it works (transcribe -> align -> interpolate)

Rather than teacher-forcing the text through the decoder, forced alignment
reuses the transcription pipeline, which makes it robust to pauses, silences
and hold music:

1. The audio is **transcribed** with the normal longform pipeline, producing
   the model's own hypothesis words *with* cross-attention timestamps. The
   timestamps come from the model's own output (where the cross-attention is
   sharp), and pauses are represented for free.
2. The reference transcript is **aligned** to the hypothesis at the word level
   (`difflib.SequenceMatcher`). Matched words inherit the hypothesis timestamp
   directly.
3. Reference words with no hypothesis match (ASR substitutions, fillers the
   model rendered differently, etc.) are **interpolated** across the interval
   between their surrounding matched anchors, proportional to word length.

Because every reference word is bounded by its two neighboring anchors, a word
can never drift far: there is no catastrophic desync, even on long
conversational audio with multi-second pauses. The trade-off is that unmatched
reference words get interpolated (approximate) times rather than direct
acoustic onsets.

```python
result = model.forced_align(
    "long_audio.wav", transcript_text,
    mode="verbatim",                  # transcription mode for the internal pass
    longform_strategy="continuation",
    hallucination_mitigation=True,
)
```

### Longform Transcription

> Deep dive: [Longform transcription with conditional continuation](https://www.nyra-labs.com/research/longform-continuation)

Audio longer than 30 seconds is automatically chunked. Three strategies are
available:

| Strategy | How it works | Trade-offs |
|----------|-------------|------------|
| `"continuation"` (default) | Sequential: each chunk's decoder prompt includes the last K confirmed words from the previous chunk. | Best quality; cannot be parallelised. |
| `"chunked_lcs"` | Independent: all chunks decoded separately, then stitched by longest-common-subsequence at word level in the overlap region. | Parallelisable; slightly lower accuracy at boundaries. |
| `"token_lcs"` | Independent: like `chunked_lcs` but stitching happens at the token level (HuggingFace pipeline style). | Parallelisable; token-level alignment. |

```python
# Continuation context (default, best quality)
result = model.transcribe("long_audio.wav", longform_strategy="continuation")

# Chunked word-level LCS (parallelizable)
result = model.transcribe("long_audio.wav", longform_strategy="chunked_lcs")

# Token-level LCS
result = model.transcribe("long_audio.wav", longform_strategy="token_lcs")
```

#### How continuation works

The model was trained with a context-continuation objective.  Given a
prompt like `{mode_tags} <ctx> last few words <ectx>`, it outputs only
the text that continues beyond those context words.

1. The audio is sliced into overlapping 30-second windows with a
   configurable stride (default 26 s = 4 s overlap).
2. The first chunk is decoded without context.
3. Each subsequent chunk's prompt includes the last `context_words`
   confirmed words from the accumulated transcript.
4. At every non-final chunk boundary, trailing words are dropped to avoid
   partial-word artefacts.  With `timestamp_aware_drop=True` (default) the
   drop is **overlap-aware**: a trailing word is dropped only when its audio
   starts inside the overlap region, i.e. only when the next window actually
   re-covers it (`drop_words` caps how many may be dropped; words the next
   window cannot re-cover are always kept, never lost).  With
   `timestamp_aware_drop=False` the legacy fixed count of `drop_words`
   trailing words is dropped.
5. The final chunk keeps all its words.

Tune longform parameters:

```python
result = model.transcribe(
    "long_audio.wav",
    longform_strategy="continuation",
    stride=26.0,           # seconds between chunks (4s overlap)
    context_words=12,      # words passed as context to next chunk
    drop_words=2,          # cap on words dropped at chunk boundaries
    timestamp_aware_drop=True,  # only drop words the next window re-covers
)
```

These parameters live in `crisperwhisper/longform/base.py` (`LongformConfig`)
and are passed through the `transcribe()` API.

#### Temperature fallback (collapse recovery)

Greedy decoding occasionally *collapses* on a chunk: the model emits a
confident but near-empty transcription (e.g. `"Meanwhile."` for 30 s of
dense speech).  With `temperature_fallback=True` (default, both backends)
each chunk is coverage-checked: when speech clearly fills the audio but
almost no words came out (confirmed against a sibling-mode decode), the
chunk is re-decoded with an escalating temperature ladder
(0.4 → 0.6 → 0.8 → 1.0, several seeded draws each) and the first decode
that covers the audio wins.  See `crisperwhisper/fallback.py`.

Note: the fallback needs the engine's `generate_sampled` primitive, which
the speculative decoder does not expose, so with
`speculative_decoding=True` the fallback is inactive (transcription
proceeds normally without it).

Temperature fallback is the **first** of two recovery stages in the continuation
pipeline; early-EOT recovery (below) runs after it. They target different
failure modes and compose cleanly — see the ordering note at the end of the next
section.

#### Early-EOT recovery (context-conditioned truncation)

A distinct failure mode from a collapse: some context-conditioned checkpoints
(notably `large_pro`) can emit an **over-confident end-of-text at a
sentence-final pause** when a continuation context is present, truncating the
rest of a chunk's audio.  Because the continuation prompt carries the previous
words, a pause after a completed sentence reads as "utterance finished". On the
default 30 s / 26 s geometry the collapsing chunk is frequently the *last* one,
so the loss is silent and the overlap cannot recover it.  It affects `verbatim`
and `intended` identically (the trigger is the context, not the mode tag).

With `early_eot_recovery=True` (default, both backends, `continuation` strategy)
each chunk's stop is gated on three conditions, all of which must hold to
intervene. They are evaluated **cheapest-first**, so a healthy chunk is dismissed
without any extra compute:

1. **Speech remains** (free) — there are `≥ tail_min` seconds of *speech-active*
   audio (mel-energy gate) after the last transcribed word, where the last-word
   position comes from the cross-attention word timings already extracted for
   this chunk. Mel energy alone cannot tell a premature stop from a window-edge
   stop — only the decode's position relative to where speech ends can. `tail_min`
   is 4 s on non-final chunks (the overlap re-covers anything lost inside it) and
   2 s on the final chunk (nothing re-covers it). On a healthy chunk the decode
   already reached the end of speech, so the gap is ~0 and the gate stops here —
   **no forward pass**.
2. **Suspect stop** — only now is `P(EOT)` measured (one teacher-forced pass).
   A confident stop (`P(EOT) ≥ 0.7`) is left alone. This is also what makes
   trailing silence/noise safe: at a genuine end the model stays highly confident
   (≈1.0) even when loud non-speech follows, so the gate never fires there.
3. **Confident-termination guard** — the chunk is re-decoded with EOT forced
   past the premature stop, and the longer decode is kept **only if it then
   reaches a confident EOT** (`P(EOT) ≥ 0.9`).  A genuine collapse finds a new
   confident sentence-end when pushed past the pause; a hallucination into
   silence/noise (including a long-phrase repetition loop) never does, so it is
   reverted to the original stop.  This guard is what prevents the gate from
   ever forcing the decode into a hallucination.

```python
# On by default; disable to get the raw (possibly truncated) decode:
result = model.transcribe("long_audio.wav", early_eot_recovery=False)

# Applies to transcribe_dual too — recovers verbatim + intended in one pass:
verbatim, intended = model.transcribe_dual("long_audio.wav")
```

Because the gap check (step 1) is free and dismisses healthy chunks, the extra
cost is paid **only on chunks that actually stopped early with speech left** — a
teacher-forced `P(EOT)` pass, plus a re-decode when it then triggers. In
`transcribe_dual` the gate runs per row: healthy rows are untouched, so the
shared batched decode keeps its speed; only a collapsed row falls back to a
single-prompt re-decode for its own recovery.

Thresholds live in `EarlyEotConfig` (`crisperwhisper/longform/base.py`); the
gate itself is `crisperwhisper/longform/early_eot.py`.  It needs the engine's
`eot_probability` / `greedy_stops_and_decode` primitives (both backends provide
them; on `ct2` they reuse the fork's incremental `prefill`/`forward_step`).  It
is active on the `continuation` strategy (`transcribe` and `transcribe_dual`)
with `timestamp_aware_drop=True` (the default), and is a no-op on short
(single-chunk) audio and on engines without the primitives (e.g. the speculative
decoder).

**Ordering vs. temperature fallback.** Within each chunk the pipeline runs
hallucination repair → **temperature fallback** → **early-EOT recovery**, so the
temperature fallback effectively takes precedence: it acts first, on the raw
greedy decode. The two handle *different* failures — temperature fallback rescues
a **total collapse** (speech fills the chunk but almost no words came out) by
re-sampling at higher temperature; early-EOT rescues a **partial** stop (the
chunk transcribed fine, then quit at a sentence pause with speech left) by
forcing a greedy continuation. They compose without conflict: when the
temperature fallback restores full coverage, the last word already reaches the
end of speech, so early-EOT's gap is ~0 and it does not fire. Each can be
toggled independently (`temperature_fallback`, `early_eot_recovery`).

> **Serving note (ct2): drive the model from ONE thread.** The recovery's
> incremental ct2 primitives (`prefill`/`forward_step`/`forward_batch`) are
> affine to the thread that *created* the model — CTranslate2 binds decoder
> state and the CUDA context to it. If you load the model on one thread and run
> inference on another (e.g. a web framework's request threadpool), the recovery
> becomes **non-deterministic**: `P(EOT)` wobbles around the trigger and
> whole-sentence recovery flips on/off between otherwise-identical requests. The
> atomic batched decode hides this; the step-wise recovery exposes it. Load
> **and** run the model on a single dedicated thread — e.g. a
> `ThreadPoolExecutor(max_workers=1)` that both constructs the model and runs
> every `transcribe` / `transcribe_dual` call (this also serializes the GPU).

#### Skipped retakes (skip repair)

Speakers often restart a sentence: *"bei gleicher Last im vierzehn-Zoll-Modell
habe, bei gleicher Last im vierzehn-Zoll-Modell habe ich …"*. Talking-head
recordings (A-roll, podcasts recorded in takes) are full of these. The greedy
decode can treat the second take as already transcribed and jump past it:

* **at a chunk boundary** — the continuation context ends in the repeated
  phrase, the overlap audio holds it twice, and the model anchors on the
  *later* copy, so the chunk starts after the retake;
* **inside a chunk** — the retake is folded into the take that follows.

Both leave the same mark on the word timeline: a long jump between two
consecutive words with speech in between. With `skip_repair=True` (default,
`continuation` strategy with `timestamp_aware_drop=True`, **verbatim mode
only**) each chunk is checked for a jump of ≥ 1.5 s holding ≥ 1 s of
speech-active audio (the same mel-energy gate as early-EOT). A hit is
re-decoded from where the earlier word ended:

* at a chunk boundary **without context**, the trained "absent context" case,
  so the model transcribes from the window start instead of re-anchoring on the
  repeated phrase;
* inside a chunk with the last two words as context.

The re-decode is kept only if its first word starts inside the gap; a gap that
holds music, noise or background voices re-decodes to the same resume point
and is left alone. An echo of the last confirmed word at the very start of the
window is dropped. If a repair window decodes past the chunk end, every word
the next window re-covers is dropped at the boundary, so nothing is
transcribed twice.

The **intended** transcript is never repaired: it leaves retakes out on
purpose, so a speech gap there is correct output.

```python
# On by default; disable to get the raw decode:
verbatim, intended = model.transcribe_dual("take.wav", skip_repair=False)
```

Measured on `CrisperWhisper2.0_large`, German (verbatim WER against
ElevenLabs Scribe v2):

| set | default 2.1.0 | `skip_repair=True` |
|---|---|---|
| talking-head clip with two retakes (2 min) | 11.6 % WER, 2 retakes lost | 8.6 % WER, both recovered |
| 12 YouTube clips, 1 h, no edits | 10.06 % | 10.06 % (identical output) |
| same clips + 202 injected retakes | 13 retakes lost, 11.41 % | 8 lost, 11.04 % |

A chunk without a suspicious gap costs nothing; a repair is one extra
window decode. Retakes of only a few words leave jumps under the 1.5 s
threshold and are still missed; lowering it to 1.0 s caught one more of the
202 retakes while starting to rewrite ordinary pauses on unedited speech.
Thresholds live in `SkipRepairConfig`
(`crisperwhisper/longform/skip_repair.py`, on `LongformConfig.skip_repair`).

### Speculative Decoding (ct2 backend only)

> Deep dive: [Faster inference and mitigating hallucinations](https://www.nyra-labs.com/research/killing-hallucinations)

Uses a smaller draft model to propose tokens that the main model verifies
in a single batched pass. The custom CTranslate2 fork provides KV-cache
persistence and GPU-side argmax, eliminating the overhead that makes naive
speculative decoding slower.  This feature is **only available on the
`ct2` backend**; on `transformers` it is ignored (with a warning).

```python
model = CrisperWhisperModel(
    "nyrahealth/CrisperWhisper2",
    backend="ct2",
    draft_model="nyrahealth/CrisperWhisper2-turbo",
    # speculative_k="auto" is the default (self-tuning K)
)

# Strict mode (default): output identical to main model alone
result = model.transcribe("audio.wav", speculative_decoding=True)

# Semantic mode: accepts punctuation/casing differences for higher throughput
result = model.transcribe(
    "audio.wav",
    speculative_decoding=True,
    speculative_mode="semantic",
)
```

#### Choosing K (`speculative_k`)

`K` is the number of tokens the draft proposes per verify round. The right
value depends on how often the draft is correct (its acceptance rate),
which varies by audio. You don't have to tune it:

```python
# Self-tuning (default): the model finds a good K on its own:
model = CrisperWhisperModel(..., speculative_k="auto")

# Fixed K: pin it to a constant:
model = CrisperWhisperModel(..., speculative_k=10)
```

- **`"auto"` (default)**: K self-tunes to the draft's acceptance with an
  AIMD controller (additive-increase / additive-decrease, as in HF assisted
  decoding): a round where every drafted token is accepted bumps K up by two;
  any rejection nudges it down by one. The controller's K **persists across
  chunks** of a transcription (and is re-seeded at the start of each new
  audio), so over a file it converges to the acceptance-driven equilibrium,
  roughly the K at which about a third of the rounds fully accept. The +2/−1
  up-bias keeps K near the cap when the draft's acceptance is high (where the
  wall-time optimum sits for `large-v2` + `turbo`) while still backing off on
  low-acceptance audio. K is capped at 16; no window or seed needs hand-tuning.
- **`<int>`**: a fixed K (no adaptation).

Strict speculative decoding is **output-preserving regardless of K**, so
`K` only affects throughput, never the transcript. In benchmarks on
`large-v2` + `turbo`, `"auto"` matches the best hand-picked fixed K on both
high- and low-acceptance audio without any tuning.

Power users can instead supply an explicit adaptive window via
`min_speculative_tokens` / `max_speculative_tokens` (the controller then
self-tunes within those bounds instead of the `"auto"` defaults). The
legacy `num_speculative_tokens=<int>` argument still works as an alias for
a fixed K.

**Speedup by audio length (strict mode):**

| Audio Length | Speedup vs Normal |
|-------------|-------------------|
| < 10s | ~0.8x (overhead dominates) |
| 20-30s | **1.25-1.39x** |
| 30-90s (longform) | **1.24-1.38x** |

Speculative decoding is automatically disabled for short audio where it
would not provide a benefit.

### Quantization

```python
# FP16 (default, fastest on modern GPUs)
model = CrisperWhisperModel("nyrahealth/CrisperWhisper2", compute_type="float16")

# INT8+FP16 (smaller model size, similar speed)
model = CrisperWhisperModel("nyrahealth/CrisperWhisper2", compute_type="int8_float16")
```

### Hallucination Mitigation

> Deep dive: [Faster inference and mitigating hallucinations](https://www.nyra-labs.com/research/killing-hallucinations)

Repetition-loop detection and repair is enabled by default
(`hallucination_mitigation=True`) on **both backends**.  It can be disabled
per call:

```python
result = model.transcribe("audio.wav", hallucination_mitigation=False)
```

The system uses **context repair**: the model decodes freely with no
per-step constraints.  After each greedy pass the output is scanned for
consecutive n-gram repetitions.  When a loop is found the output is
rewound, one "escape" token is forced (the loop-starting token is banned
for that single step), and free decoding resumes.  The `ct2` backend runs
this via `crisperwhisper.hallucination.generate_with_repair`; the
`transformers` backend re-implements the same control flow natively in
`TransformersEngine.generate_with_repair`, reusing the shared loop
detector (`find_token_loop`) and thresholds.

#### Per-ngram thresholds

Different n-gram sizes use different repetition thresholds: short
unigrams require more repeats before triggering a repair than long
phrases which are almost never genuine speech:

```python
# crisperwhisper/hallucination.py
DEFAULT_REPAIR_THRESHOLDS: dict[int, int] = {
    1: 8,   # single tokens: 8 consecutive copies
    2: 8,   # bigrams
    3: 4,   # trigrams
    4: 3,   # 4-grams
    5: 3,   # 5-grams
}
```

To adjust these thresholds globally, edit `DEFAULT_REPAIR_THRESHOLDS` in
`crisperwhisper/hallucination.py`, or pass custom thresholds at call-time
via the lower-level API:

```python
from crisperwhisper.hallucination import generate_with_repair

gen_ids, n_repairs = generate_with_repair(
    engine, features, prompt_tokens,
    detect_reps={1: 10, 2: 6, 3: 3, 4: 2, 5: 2},  # custom thresholds
    keep_reps=1,       # copies kept after rewind
    max_repairs=3,     # max rewind cycles before giving up
)
```

#### Other strategies (advanced)

Two additional strategies exist in `crisperwhisper/hallucination.py`:

- **`generate_with_blocking`**: real-time n-gram blocker that bans the
  loop-starting token at each decoding step.  Used internally when
  step-level control is needed.
- **`find_token_loop`**: post-hoc scanner used as a safety net after
  speculative decoding (where step-by-step blocking is not possible).

## Result Object

```python
result = model.transcribe("audio.wav")

result.text               # full transcript
result.language           # language code
result.mode               # "verbatim", "intended", "verbatimize" or "forced_align"
result.duration           # audio duration in seconds
result.processing_time    # inference time in seconds
result.chunks             # per-chunk details (longform only)
result.words              # list[WordTimestamp] when transcribed with
                          # word_timestamps=True or word_confidence=True,
                          # otherwise None.  v1 models populate this
                          # automatically; v2 models populate it only
                          # when a flag is set.
result.timing_method      # "attention" | "forced_aligner" (None without words)
```

Each entry of `result.words` is a `WordTimestamp(word, start, end)`,
with `start`/`end` in seconds of the original audio (already lifted out
of chunk-local coordinates for longform). With `word_confidence=True`
each word also has:

* `probability: float` — mean of the word's token probabilities
* `tokens: list[TokenProbability]` — one `(token, token_id, probability)`
  per (non-special) token of the word

With `timing_method="forced_aligner"` each word the aligner placed also has
`timing_confidence`, `kind` and `phones` (see
[Timing method](#timing-method-attention-vs-forced-aligner)). All of these
fields are `None` when they don't apply.

## Model Conversion

On the `ct2` backend, HuggingFace models are automatically converted to
CTranslate2 format on first load.  Converted models are cached in
`~/.cache/crisperwhisper/` (override with `$CRISPERWHISPER_CACHE`).  The
`transformers` backend loads HuggingFace weights directly and needs no
conversion.

Pass a pre-converted CTranslate2 model directory directly (ct2), or a
HuggingFace id/dir (either backend):

```python
model = CrisperWhisperModel("/path/to/ct2_model", backend="ct2")
model = CrisperWhisperModel("/path/to/hf_model", backend="transformers")
```

## Architecture

```
CrisperWhisperModel          (public API; selects backend)
  ├── backends
  │     ├── CT2Engine         (CTranslate2 runtime; bulk
  │     │                      generate_greedy_with_attention + on-device
  │     │                      concat/head-mean GPU->CPU transfer)
  │     ├── SpeculativeDecoder (draft/main verification with KV-cache; ct2)
  │     └── TransformersEngine (pure torch; cross-attention captured inline
  │                            during generation with eager attention; the
  │                            teacher-forced pass remains only as the
  │                            forced-aligner primitive)
  ├── PromptBuilder          (verbatim/intended/hotword/verbatimize prompts)
  ├── Longform strategies    (continuation, chunked_lcs, token_lcs)
  ├── HallucinationRepair    (repetition detection + regeneration; per
  │                           backend, sharing find_token_loop)
  ├── WordTimingExtractor    (vectorised viterbi alignment of cross-
  │                           attention + mel-energy blank states ->
  │                           WordTimestamp; backend-agnostic)
  └── ModelConverter         (HF → CT2 with custom token handling; ct2)
```

The shared algorithms (prompt building, word timing, longform, repair,
temperature fallback) depend only on a small engine interface,
documented as `crisperwhisper.interfaces.EngineProtocol`, so both
`CT2Engine` and `TransformersEngine` run them unchanged.

## API Reference

### `CrisperWhisperModel`

```python
CrisperWhisperModel(
    model_name_or_path: str,
    *,
    backend: str = "auto",              # "auto" | "ct2" | "transformers"
    compute_type: str = "float16",
    device: str = "auto",
    device_index: int = 0,
    draft_model: str | None = None,     # ct2 only (speculative decoding)
    speculative_k: int | str = "auto",  # ct2 only: "auto" (self-tuning) | <int> (fixed)
    num_speculative_tokens: int | None = None,  # deprecated alias for fixed speculative_k=<int>
    min_speculative_tokens: int = 0,    # ct2 only: explicit adaptive-K window (power users)
    max_speculative_tokens: int = 0,    # ct2 only: explicit adaptive-K window (power users)
    cache_dir: str | Path | None = None,  # ct2 conversion cache
    forced_aligner: ForcedAligner | None = None,  # for timing_method="forced_aligner"; default created on first use
)
```

`speculative_k` controls how many tokens the draft proposes per round.
`"auto"` (default) self-tunes it to the draft's acceptance and persists the
learned value across chunks; pass an int for a fixed K. See
[Speculative Decoding](#speculative-decoding-ct2-backend-only).

### `transcribe()`

```python
model.transcribe(
    audio,                              # file path or numpy array
    *,
    language: str = "en",
    mode: str = "verbatim",             # "verbatim" or "intended"
    hotwords: list[str] | None = None,
    sr: int | None = None,              # sample rate when audio is a numpy array
    longform_strategy: str = "continuation",
    chunk_duration: float = 30.0,       # longform window length (<= 30s)
    stride: float = 26.0,
    context_words: int = 12,
    drop_words: int = 2,
    timestamp_aware_drop: bool = True,  # overlap-aware boundary drop (see Longform)
    temperature_fallback: bool = True,  # coverage-gated collapse recovery
    max_new_tokens: int = 256,
    speculative_decoding: bool = False,
    speculative_mode: str = "strict",   # "strict" or "semantic"
    hallucination_mitigation: bool = True,
    word_timestamps: bool = False,      # populate result.words
    word_confidence: bool = False,      # implies timestamps; per-word/token probs
    alignment_heads: list[tuple[int, int]] | None = None,
    suppress_tokens: list[int] | None = None,  # None = generation_config default
    timing_method: str = "attention",   # "attention" | "forced_aligner" (English)
) -> TranscriptionResult
```

### `transcribe_dual()`

Decode several modes of one audio in a single batched pass (ct2 + v2 only).
Returns one `TranscriptionResult` per mode, in `modes` order. See
[Both modes at once](#both-modes-at-once-transcribe_dual-ct2-only) for the
~1.9x speedup and the float16 exactness caveat on longform.

```python
model.transcribe_dual(
    audio,                                  # file path or numpy array
    *,
    language: str = "en",
    modes: tuple[str, ...] = ("verbatim", "intended"),
    hotwords: list[str] | None = None,
    sr: int | None = None,
    longform_strategy: str = "continuation",  # only "continuation" supported
    chunk_duration: float = 30.0,
    stride: float = 26.0,
    context_words: int = 12,
    drop_words: int = 2,
    timestamp_aware_drop: bool = True,
    temperature_fallback: bool = True,       # per-row collapse recovery
    max_new_tokens: int = 256,
    hallucination_mitigation: bool = True,   # per-row repair fallback
    word_timestamps: bool = False,           # captured inline per mode
    word_confidence: bool = False,           # implies timestamps; inline log-probs
    alignment_heads: list[tuple[int, int]] | None = None,
    suppress_tokens: list[int] | None = None,  # shared across modes
    timing_method: str = "attention",        # applied per mode
) -> tuple[TranscriptionResult, ...]
```

### `verbatimize()`

```python
model.verbatimize(
    audio,
    transcript: str,
    *,
    language: str = "en",
    sr: int | None = None,
    max_new_tokens: int = 256,
    hallucination_mitigation: bool = True,
    suppress_tokens: list[int] | None = None,
    word_timestamps: bool = False,
    word_confidence: bool = False,      # implies timestamps
    timing_method: str = "attention",   # "attention" | "forced_aligner"
) -> TranscriptionResult
```

### `forced_align()`

```python
model.forced_align(
    audio,
    text: str,
    *,
    language: str = "en",
    mode: str = "verbatim",            # transcription mode for internal pass
    sr: int | None = None,
    longform_strategy: str = "continuation",
    hallucination_mitigation: bool = True,
    alignment_heads: list[tuple[int, int]] | None = None,
    timing_method: str = "attention",  # "forced_aligner": nyra aligner, no ASR pass
) -> TranscriptionResult  # mode="forced_align", result.words populated
```

With `"attention"`, transcribes the audio, then aligns the reference `text`
to the hypothesis and interpolates unmatched words; works on all backends.
With `"forced_aligner"`, aligns `text` directly (English).

### `ForcedAligner`

```python
ForcedAligner(
    *,
    pro: bool = False,                  # noise-robust model
    model: str | Path | None = None,    # HF repo id or local dir; overrides the per-language default
    device: str | None = None,          # None = CUDA when available
    precision: str | None = None,       # "fp16" | "bf16" | "fp32"; None = fp16 on CUDA
    segment_gap: float | None = None,   # None = one pass; a number splits at attention pauses longer than this
    segment_pad: float = 0.5,           # audio around each segment's words, seconds
)
aligner.align(audio, text, *, language="en", sr=None) -> TranscriptionResult
aligner.supported_languages() -> tuple[str, ...]
```

## License

The inference code in this repository is **MIT** (see [LICENSE](LICENSE)).

The **model weights are licensed separately**: the standard models under the
[Nyra Health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md)
(non-commercial use; commercial licensing available), the Pro models under
commercial license only. See the [README](README.md#license) and the
[model cards](https://huggingface.co/nyralabs).
