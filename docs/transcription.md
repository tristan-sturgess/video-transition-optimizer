# Transcription measurements

Which numbers matter for choosing a transcription model, and the published results used to choose CrisperWhisper 2.0. None of these figures were measured on this project's sample recordings. Checking a sample is still part of Milestone 1.

The model decision itself is in [architecture.md](architecture.md#transcription).

## What to measure

A frame of the sample recordings is about 42 ms. Transcript timestamps are a hint; the cut is then moved using the audio. The transcript still has to contain the filler, and the hint has to land near the sound.

Three measurements match that job. Ordinary word error rate on a cleaned transcript does not, because a model that writes "um" can score worse than one that deletes it.

| Measurement | What it answers | Which way is better |
| --- | --- | --- |
| **Filler F1** | Of the "um"s and "uh"s that were spoken, how many were written, without inventing extras? | Higher |
| **Disfluency F1** | The same idea for fillers, repetitions, cut-off words, and vocal sounds such as laughter, taken together. | Higher |
| **Verbatim word error rate (vWER)** | Word error against a transcript that keeps the disfluencies. | Lower |
| **Word-boundary error** | How far a word's start and end are from the real sound, in milliseconds. | Lower |

F1 here is the usual balance of misses and false alarms. A filler the model skips and a filler it invents both count against it.

Word error rate (WER) is the share of words inserted, deleted, or substituted against a reference. **vWER** uses a verbatim reference. Leaderboard WER usually uses a cleaned reference. Those two numbers are not comparable.

## Verbatim results

[Nyra Verbatim Speech Benchmark](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark), English, 4,957 clips with human-labeled verbatim references. Sorted by disfluency F1.

| Model | Disfluency F1 | Filler F1 | vWER |
| --- | ---: | ---: | ---: |
| CrisperWhisper 2.0 Pro | 93.2% | 95.7% | 3.0% |
| CrisperWhisper 2.0 | 90.7% | 94.3% | 3.6% |
| ElevenLabs Scribe v2 | 90.3% | 95.5% | 3.2% |
| CrisperWhisper 1.0 | 71.4% | 81.8% | 6.2% |
| NVIDIA Canary 1B v2 | 26.6% | 26.7% | 9.0% |
| Whisper large-v3 | 9.7% | 9.4% | 10.2% |

CrisperWhisper 2.0 is the model this project uses. The Pro row is there because it is the top of the same benchmark. ElevenLabs Scribe v2 is a closed API, included as a point of comparison. Whisper large-v3 keeps about one filler in ten on this set.

WhisperX is not a separate row. It transcribes with Whisper, then aligns those words to the audio. A filler Whisper never wrote has no timestamp to align.

On the benchmark's smaller German set the same gap shows up: CrisperWhisper 2.0 at 89.9% disfluency F1 and 5.8% vWER, Whisper large-v3 at 0.6% and 24.2%.

The CrisperWhisper 1.0 paper reports an earlier verbatim comparison, against Whisper large-v2. IER is the paper's insertion error rate, used there to count words the model dropped.

| Model | AMI WER | AMI IER | TED-LIUM WER | TED-LIUM IER |
| --- | ---: | ---: | ---: | ---: |
| Whisper large-v2 | 16.82% | 11.77% | 4.01% | 3.08% |
| CrisperWhisper 1.0 | 9.72% | 2.26% | 3.26% | 0.75% |

Source: [CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions](https://arxiv.org/abs/2408.16589), Table 2.

No per-size filler or timing numbers (large, medium, small, turbo) were in these comparisons. Nyra describes large as the quality default, medium as close to it, and turbo as faster with some loss. Measuring that on the samples is later work, noted in the [roadmap](roadmap.md#after-milestone-1).

## Word-boundary error

Nyra's read-speech test on TIMIT. Mean absolute error over word boundaries, counted only on words that system got right.

| System | Boundary error |
| --- | ---: |
| CrisperWhisper 2.0 | 29.6 ms |
| xAI Grok Speech-to-Text | 37.1 ms |
| CTC-seg | 49.3 ms |
| ElevenLabs Scribe v2 | 51.3 ms |
| NeMo-FA | 60.0 ms |
| Deepgram Nova-3 | 63.3 ms |
| WhisperX | 64.8 ms |
| Cartesia Ink-Whisper | 69.4 ms |
| NVIDIA Canary | 85.5 ms |

Source: the word-timing table in the [CrisperWhisper repository](https://github.com/nyrahealth/CrisperWhisper).

An independent aligner benchmark, [FA-Bench](https://arxiv.org/abs/2609.32396), scores WhisperX on a different rule: the aligner is given the correct transcript, so the number is timing only, and a boundary counts as a hit only when it falls inside a tolerance. On clean audio, WhisperX's mean absolute error is 37.2 ms on TIMIT and 41.7 ms on Buckeye. The share of boundaries within 20 ms is 0.18 and 0.16. Within 50 ms it is 0.43 and 0.49.

The 1.0 paper also compares word segmentation on synthetic speech, with a 200 ms collar. F1 requires the word to match and to overlap the reference in time. mIoU is the overlap of the time spans.

| Model | Clean F1 | Clean mIoU | Noisy F1 | Noisy mIoU |
| --- | ---: | ---: | ---: | ---: |
| Whisper, cross-attention timestamps | 74.7 | 51.4 | 68.3 | 49.8 |
| WhisperX | 76.7 | 61.5 | 59.0 | 44.3 |
| CrisperWhisper 1.0 | 84.7 | 63.4 | 79.5 | 60.5 |

Source: the same paper, Table 1. The noisy column adds a second voice, white noise, or other noise at a 1:5 signal-to-noise ratio.

## Cleaned-transcript word error

These scores use cleaned references. A low number here does not mean the model kept the fillers. Canary's filler F1 on the verbatim benchmark is 26.7% despite a cleaned-transcript WER close to Whisper's.

Hugging Face Open ASR Leaderboard, English average across 11 datasets, snapshot dated 17 October 2026, as reported by [Whisper vs Parakeet](https://metavert.io/compare/whisper-vs-parakeet):

| Model | Average WER |
| --- | ---: |
| Parakeet-TDT-0.6B-v2 | 6.02% |
| Parakeet-TDT-0.6B-v3 | 6.18% |
| Whisper large-v3 | 7.16% |
| Whisper large-v3 turbo | 7.64% |

An earlier table of that leaderboard, from the [Canary and Parakeet paper](https://arxiv.org/abs/2509.14128), includes speed. RTFx is how many times faster than realtime the run was. Compare it only inside one table: the figure moves with hardware and batch size.

| Model | Average WER | RTFx |
| --- | ---: | ---: |
| Parakeet-TDT-0.6B-v3 | 6.32% | 3333 |
| Canary-1B-v2 | 7.15% | 749 |
| Whisper large-v3 | 7.44% | 146 |

Parakeet-TDT-0.6B is not in the verbatim benchmark, so there is no filler F1 or vWER for it here. It does emit its own word timestamps.
