---
language:
  - en
license: mit
pipeline_tag: text-to-speech
tags:
  - piper
  - vits
  - tts
  - onnx
  - speech-synthesis
  - speak-and-spell
  - tms5100
  - retro
  - sound-design
  - audio
---

# Speak & Spell Neural (`speaknspell_mitch`, e274)

[Русская версия (README_RU.md)](README_RU.md)

*Built for the industrial/nu-metal project **Apologize** ([@Apologize_raw](https://t.me/Apologize_Raw)).*

An offline neural Text-to-Speech (TTS) model built on **Piper VITS**, recreating the timbre and cadence of the original **Texas Instruments Speak & Spell** speech synthesizer (Mitch voice / original English cartridges). Unlike ROM emulators or sample libraries, this model synthesizes **arbitrary English text**, including words outside the original hardware vocabulary.

The model outputs a clean neural audio signal (22,050 Hz, mono), designed to work either standalone or paired with a **TMS5100** chip and speaker-enclosure DSP emulation (including inside the **SPEAK & SPELL NEURAL** VST3 plugin and mobile wrapper).

## Audio Samples

| Sample | Description | Preview |
| :--- | :--- | :--- |
| `samples/apologize_fp32_clean.wav` | Clean neural output (FP32) | <audio controls src="samples/apologize_fp32_clean.wav"></audio> |
| `samples/test_fp32_clean.wav` | Benchmark phrase (FP32, 7.13 s) | <audio controls src="samples/test_fp32_clean.wav"></audio> |
| `samples/test_int8_clean.wav` | Benchmark phrase (INT8, 7.17 s) | <audio controls src="samples/test_int8_clean.wav"></audio> |

*(Note: Inline HTML `<audio>` players render natively on Hugging Face; on GitHub, click the filenames in `samples/` to download or preview.)*

## Model Files

| File | Purpose | Size / Status |
| :--- | :--- | :--- |
| `models/speaknspell_mitch_int8.onnx` | **Recommended production model** (dynamic INT8 quantization) | 20.74 MB (21,743,570 bytes) |
| `models/speaknspell_mitch_int8.onnx.json` | Piper configuration for the INT8 model | 5.84 KB |
| `models/speaknspell_mitch_fp32.onnx` | Full-precision reference model (FP32) | 60.57 MB (`e274`) |
| `models/speaknspell_mitch_fp32.onnx.json` | Piper configuration for the FP32 model | 5.84 KB |
| `models/speaknspell_config.json` | Base model config and dataset phoneme statistics | 5.84 KB |
| `samples/` | Reference audio samples (`apologize_fp32_clean.wav`, `test_fp32_clean.wav`, `test_int8_clean.wav`) | 22,050 Hz, mono WAV |

> For DAW plugins, mobile apps, and everyday synthesis, `speaknspell_mitch_int8.onnx` is recommended: it is roughly 3× smaller than the FP32 version with virtually identical audio quality.

## Technical Specifications

| Parameter | Value |
| :--- | :--- |
| Architecture | Piper VITS (single-speaker) |
| Piper Format Version | `1.5.0` |
| Release Checkpoint | Epoch 274 (`e274`) |
| Language & Phonemizer | English (`en-us`), `espeak` |
| Sample Rate (clean output) | 22,050 Hz, 16-bit PCM, mono |
| `hop_length` | 256 |
| Symbol Vocabulary Size (`num_symbols`) | 256 (166 active entries in `phoneme_id_map`) |
| Speaker Count (`num_speakers`) | 1 (`default_speaker_id: 0`) |
| Default Inference Parameters | `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8` |

## Training & Dataset

- **Training pipeline:** Fine-tuning Piper VITS from a warm start (`en_US/ryan/medium`) with timbre distillation via **Seed-VC** on **Kaggle (2×T4)**.
- **Corpus sources:** Original English Speak & Spell cartridges + expanded corpus matched to the TMS5100 timbre.
- **Corpus statistics (from `phoneme_counts`):**
  - Total phoneme tokens: **88,405**
  - Unique phonemes and markers: **52**
  - Spaces (word boundaries): **9,150**
  - Punctuation: `,` — **2,844**, `.` — **1,880**, `?` — **200**, `!` — **92**
  - Stress and length markers: `ˈ` — **10,541**, `ˌ` — **716**, `ː` — **3,685**

At epoch `e274`, the model generalizes cleanly to unseen phrases without overfitting or looping artifacts.

## Quantization (FP32 vs. INT8)

`speaknspell_mitch_int8.onnx` uses **safe dynamic quantization**:

- Linear layers (`MatMul` / `Gemm`) are quantized to INT8.
- HiFi-GAN vocoder convolutional layers remain in FP32 to prevent high-frequency ringing and timbre degradation.

In A/B benchmark runs (`test_fp32_clean.wav` — 7.13 s vs. `test_int8_clean.wav` — 7.17 s), tonal and acoustic differences are negligible and virtually indistinguishable by ear, especially after passing through the DSP chain.

## Quick Start

### 1. Piper CLI

Place `speaknspell_mitch_int8.onnx` and `speaknspell_mitch_int8.onnx.json` in the same directory:

```bash
echo "Hello, welcome to Speak and Spell Neural." | piper \
  --model models/speaknspell_mitch_int8.onnx \
  --output_file output.wav
```

For experimental industrial / drone sound design (native phoneme stretching directly in the neural model, without DAW time-stretch artifacts):

```bash
echo "Apologize." | piper \
  --model models/speaknspell_mitch_int8.onnx \
  --length_scale 4.0 \
  --output_file apologize_drone.wav
```

### 2. Python (`piper-tts`)

```python
import wave
from piper.voice import PiperVoice

voice = PiperVoice.load(
    "models/speaknspell_mitch_int8.onnx",
    config_path="models/speaknspell_mitch_int8.onnx.json",
)

with wave.open("output.wav", "wb") as wav_file:
    voice.synthesize(
        "Spell the word apologize.",
        wav_file,
        length_scale=1.0,
        noise_scale=0.667,
        noise_w=0.8,
    )
```

### Voice Character Tuning

| Parameter | Default | Effect |
| :--- | :---: | :--- |
| `length_scale` | `1.0` | `1.15–1.30` — slower, crisper "toy" articulation; `3.0–4.0` — extreme slow-motion robotic drone for sound design; `< 1.0` — faster speech |
| `noise_scale` | `0.667` | `0.30–0.45` — flatter, more mechanical delivery with minimal pitch/timbre variation |
| `noise_w` | `0.8` | `0.30–0.50` — more uniform phoneme durations (stronger robotic cadence) |

## DSP Pairing (TMS5100) & VST3

The model is intentionally trained to output a **clean 22,050 Hz signal** without baked-in speaker distortion for maximum production flexibility:

1. **Neural synthesis (NN):** ONNX Runtime generates clean speech from text (pipeline reference latency: **~140 ms**).
2. **Post-processing (DSP):** A dedicated **TMS5100** chip and speaker-enclosure emulation stage (reference latency: **~9 ms**, 44,100 Hz / 16-bit output in DAW) adds the signature bandpass coloration, resonance, and vintage grit.
3. **Integration:** The full chain is packaged into an offline **VST3 plugin** for DAWs and the **SPEAK & SPELL NEURAL** mobile wrapper.

## Limitations & Notes

- **Language:** Trained on `espeak` English phonemes (`en-us`). Cyrillic is not natively supported — for non-standard words, proper nouns, or slang, use phonetic Latin spelling.
- **Punctuation:** Commas, periods, and question marks actively shape pauses and intonation contours.
- **Disclaimer:** Texas Instruments and Speak & Spell are trademarks of Texas Instruments Incorporated. This is an independent, unofficial fan and research project not affiliated with or endorsed by Texas Instruments.
- **License:** [MIT](LICENSE)
- **Author:** [Apologize-raw](https://github.com/Apologize-raw) (`[@Apologize_raw](https://t.me/Apologize_Raw)`)
