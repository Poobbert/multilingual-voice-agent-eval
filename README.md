# Multilingual voice-agent evaluation

**Is this market ready for a voice assistant, and if not, what should be fixed first?** A voice agent here means one narrow thing: a spoken request goes through speech recognition and then one LLM tool call. This is an evaluation harness that answers the question one market at a time: Japanese, Spanish by accent, Korean, French, Portuguese, Taiwan Mandarin, English as the control, and Mandarin–English code-switching. Each headline rate and each paired difference comes with an interval that resamples whole speakers wherever the data names them, and the release gate is allowed to answer "not enough data".

**Status (December 2026):** the speech layer is built and measured, with five recognizers on every market. Tool-call evaluation, synthetic speech, the LLM judge, the fine-tune with its gate and the on-device check are planned. The current results cover transcripts only: where they break, for which recognizer, and by how much.

## What the speech layer shows so far

Five recognizers (Whisper small, large-v3 and large-v3-turbo; Qwen3-ASR 0.6B and 1.7B) each transcribed every test slice once with the language given, after the scoring rules had been frozen on dev. Whisper large-v3 made one more run with the language detected. Every rate below is from the test split and is copied from [`docs/REPORT.md`](docs/REPORT.md), which `make report` generates from the committed score files.

1. **The phone-sized model gives up a lot, and the cheaper large model is not a free swap.** Whisper small makes more errors than large-v3 on every slice with enough speakers to say so: 10.0% WER against 4.5% on `es/cv/mexico`, and 14.6% CER against 7.7% on `ja/fleurs`. The release gate, run on large-v3-turbo against large-v3, returns all three of its verdicts. It fails some slices, such as `es/cv/spain_south` at 7.3% against 5.1%. It passes `pt-pt/smassive`, at 7.2% against 7.9%. For most slices it says "not enough data", with a rough count of the speakers that would settle it. → [Report, section 3](docs/REPORT.md#3-small-against-large)
2. **How text is normalized can move a rate more than the choice of model.** On `pt-br/fleurs` the best system scores 5.7% WER with words in parentheses dropped and 3.7% with them kept, while the next system stands at 5.9%. On `zh/fleurs`, 30.7% of the best system's errors are a number written as digits on one side and as characters on the other: its CER is 3.9% as written and 2.8% with numbers normalized, and the next system stands at 4.4%. So each rule is frozen per language from a listening or reading tally on dev, never from which variant scores lower, and the report shows each headline rate the other way too. Where no tally exists the default stands and is marked, which is the case for both Japanese rules. → [Report, section 7](docs/REPORT.md#7-normalization)
3. **In Japanese, the surface error rate overstates, and the data adds to it.** Comparing readings in place of characters lowers every system's rate: from 7.7% to 5.4% for the best system on `ja/fleurs`, and from 23.5% to 17.0% on `ja/cv`. The reading level removes kanji-against-kana spellings of the same word and also forgives a wrong word that sounds the same, so the truth lies between the two numbers. On `ja/cv`, a few clips are too short for their reference text, which raises every system's rate. Those clips were identified by reference length against duration and have not been verified by listening. → [Report, section 5](docs/REPORT.md#5-japanese)
4. **Telling a recognizer the language is not one instruction. A direction only: these slices rest on very few conversations.** On `zh-en/ascend/en`, the English parts of code-switched Mandarin–English speech, Whisper large-v3 told "Chinese" has a WER of 94.5%, and Qwen3-ASR 1.7B given the same instruction has 20.9%. In the clips read for Whisper large-v3, it often wrote a Chinese translation of what was said. Letting it detect the language brings that slice to 22.2% and takes the Chinese parts, `zh-en/ascend/zh`, from 14.1% to 23.8% CER, mostly on short interjections that it then writes in Latin letters. → [Report, section 6](docs/REPORT.md#6-code-switching-and-language-detection)

![Error rate by slice on the test split, one panel per market and unit, each on its own scale. Blue: the system that was best on the slice's dev split, with its interval and its rate printed at the right. Gray: the other systems. Hollow: a slice with too few speakers for a headline claim.](docs/figures/headline.svg)

*Error rate by slice on the test split, from `make report`. One panel per market and unit, each on its own scale: markets hold different recordings and are not ranked against each other. Blue is the system that was best on the slice's dev split, with its interval and its rate at the right; gray, the other systems; hollow, a slice with too few speakers for a headline claim. [Report, section 1](docs/REPORT.md#1-headline) has the table.*

## What is built and what is not

| Part | State |
|---|---|
| **Data.** Speech slices for every market from six public datasets, built and checked; the assistant requests of seven markets, with a dev subset ([`docs/DATA.md`](docs/DATA.md)) | Built |
| **Normalization and metrics.** Normalizers for nine languages and for mixed Mandarin–English text (two of them, Turkish and Vietnamese, are written and tested for markets not yet added, and score no slice), one aligner for word, character and mixed error rates, a bootstrap that resamples speakers, paired comparisons ([`docs/METRICS.md`](docs/METRICS.md)) | Built |
| **Inference harness.** `asr-eval run` transcribes and resumes its own runs; `asr-eval score` re-scores stored transcripts as often as the rules change; `asr-eval import-hyps` scores transcripts made elsewhere | Built |
| **Speech baselines.** Five recognizers on every dev and test slice; `asr-eval compare` for two runs on the recordings they share; the report and its figures ([`docs/REPORT.md`](docs/REPORT.md)) | Built |
| **Release gate** with three outcomes: pass, fail, not enough data | Built as a command and tried on two untuned systems. Its real use, on a fine-tuned model, is planned |
| **Recording kit** for a small real-speech Japanese set ([`recording/README.md`](recording/README.md)) | Built. Two checks on it are still open: a try-out on a phone, and a native speaker's reading of its Japanese texts. No recording is in any result |
| **Tool calls.** Each spoken request scored twice, from a perfect transcript and from each recognizer's, to split what is lost to speech from what is lost to the language model | Planned |
| **Synthetic speech** for the markets with no real assistant-style speech, with its trustworthiness measured where real speech exists | Planned |
| **LLM judge** that says why a transcript is wrong, checked against human labels | Planned |
| **Targeted fine-tune** of the worst market, and the gate on every other market | Planned |
| **On-device check:** the same models after quantization on Apple silicon | Planned |
| **Bring-up of two new markets** through config only, a one-page brief, CI | Planned |

Nothing in the planned rows has code or a result in this repo. [`docs/DESIGN.md`](docs/DESIGN.md) describes each of them under its roadmap.

## Reproduce

The score files are committed, so the report can be rebuilt with no dataset and no GPU. You need [uv](https://docs.astral.sh/uv/), and ffmpeg for `make check` (the audio tests run it: `sudo apt install ffmpeg`):

```bash
uv sync        # Python 3.12 and every dependency (torch included: a large download)
make check     # format check, lint and the tests: CPU only, no network
make report    # rebuilds docs/REPORT.md and docs/figures/ from results/; `git diff` should stay empty
```

Making the transcripts again needs Linux or WSL2 with an NVIDIA GPU (the runs here used one RTX 4090), ffmpeg, about 115 GB of downloads, a Mozilla Data Collective account for Common Voice and a Hugging Face account for Speech-MASSIVE. [`docs/DATA.md`](docs/DATA.md) gives the steps.

```bash
cp .env.example .env                        # then fill in the keys; the file says what needs each
uv run asr-eval doctor                      # Python, torch and CUDA, the GPU, ffmpeg, disk, keys (names only)
uv run asr-eval data download               # every source, pinned and verified; resumable
uv run asr-eval data build                  # the slice lists and the 16 kHz audio cache
uv run asr-eval data check                  # every integrity rule, on the lists and the audio
uv run asr-eval models fetch                # the pinned model files, about 12 GB
uv sync --project envs/qwen-asr --locked    # Qwen3-ASR runs in an environment of its own
make smoke                                  # whisper-tiny on 10 clips of every dev slice, about a minute
uv run asr-eval run --model whisper-small --slices 'es/cv/*' --split dev --limit 50   # a scratch run
uv run asr-eval score <run_id>
uv run asr-eval compare <baseline run_id> <candidate run_id>
```

A run with `--limit` is a scratch run under `results/scratch/`, which git ignores. A full run is kept under `results/runs/`, and the harness keeps one per model, split, language mode and slice. So to make one of the committed runs again, delete its folder first: the same command then transcribes it afresh, and `asr-eval score <run_id> --check` says whether the scores come out as committed.

What a clone cannot do without those runs: the transcripts themselves are not committed, so nothing can be scored again or compared again from a clone alone. That is why the paired comparisons are committed as files under `results/comparisons/`. The listening and reading answers behind each normalization rule are kept beside the rule in `configs/metrics.yaml`.

## Data, attributions and licenses

No audio and no transcript from any dataset is in this repo. What is committed from the datasets is lists of recording IDs with durations, and which speaker or request went to which split.

| Dataset | Used for | License |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022) | Read speech in seven languages | CC BY 4.0 |
| [OpenSLR 61, 71–75](https://www.openslr.org/61/) (Guevara-Rukoz et al., LREC 2020) | Spanish by country | CC BY-SA 4.0, © 2018, 2019 Google |
| [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) (Lovenia et al., LREC 2022) | Mandarin–English code-switching | CC BY-SA 4.0 |
| [Common Voice 27.0](https://mozilladatacollective.com/) (Ardila et al., LREC 2020) | Spanish by accent, Japanese, Mandarin | CC0 1.0, plus the Mozilla Data Collective terms |
| [MASSIVE-Agents](https://huggingface.co/datasets/AmazonScience/massive-agents) (Kulkarni et al., Findings of EMNLP 2025) | Assistant requests and their tool calls | CC BY 4.0 |
| [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test) (Lee et al., Interspeech 2024) | Spoken assistant requests in four markets | CC BY-NC-SA 4.0 |
| [SLURP](https://github.com/pswietojanski/slurp) (Bastianelli et al., EMNLP 2020) | Spoken assistant requests in English | Audio CC BY-NC 4.0, text CC BY 4.0 |

[`docs/DATA.md`](docs/DATA.md) has the full citations, how each source is split, and what is never redistributed. Speech-MASSIVE and SLURP's audio are non-commercial: here they are used for evaluation only, never for training.

### Licenses

The code and the docs are under the MIT license ([`LICENSE`](LICENSE)), © 2026 Albert Vasquez. The files below are not: each keeps the terms of where it came from.

| Files | From | Terms |
|---|---|---|
| `src/asr_eval/normalize/_whisper/`: `english.py`, `basic.py`, `english.json` | [openai/whisper](https://github.com/openai/whisper), copied unchanged at a pinned commit | MIT, © 2022 OpenAI. Its notice is `LICENSE` in that folder |
| `manifests/slices/*/fleurs/` | FLEURS | CC BY 4.0 |
| `manifests/slices/es/slr/`, `manifests/splits/openslr_speakers.tsv` | OpenSLR 61, 71–75 | CC BY-SA 4.0 |
| `manifests/slices/zh-en/`, `manifests/splits/ascend_speakers.tsv` | ASCEND | CC BY-SA 4.0 |
| `manifests/requests/`, `manifests/anchor/lists.tsv` | MASSIVE-Agents: request IDs and function names | CC BY 4.0 |
| `manifests/slices/*/smassive/` | Speech-MASSIVE | CC BY-NC-SA 4.0. Each list starts with the license and the attribution |
| `manifests/slices/en/slurp/` | SLURP | Recording names from its text release, CC BY 4.0; durations measured on its audio, CC BY-NC 4.0. Each list starts with the license and the attribution |
| `manifests/slices/*/cv/`, `configs/cv_accents.yaml` | Common Voice 27.0 | CC0 1.0, and the Mozilla Data Collective terms: the dataset is not re-hosted or re-shared, and nothing here tries to identify a speaker. See the note below |

**Common Voice accents.** The Spanish lists sort clip IDs into seven accent regions, by the accent that a contributor attached to their own clips and that Common Voice releases per clip. They hold no speaker ID, no audio and no text. They are a documented exception to this project's rule against publishing per-speaker attributes, and [`docs/DATA.md`](docs/DATA.md) gives the reasons. They will be removed if Mozilla or a contributor objects. No accent label that a contributor typed is in this repo: the accent map holds Common Voice's own predefined labels, and a SHA-256 for every other. A digest hides nothing from someone who already holds the dataset; it keeps the contributors' own words out of this repo.

`manifests/build_report.json` and the generated tables of `docs/DATA.md` hold counts computed from these sources. `results/` holds this project's own measurements and no dataset content.

## Known limits

- **Speech layer only.** The report measures transcripts. Task success from those transcripts is planned work.
- **Unjudged normalization defaults.** For French, Japanese, Korean and Portuguese, no dev clip with words in parentheses was judged by ear, so those words are dropped by default. On the FLEURS slices of those four languages the other choice moves the headline rate by more than a point. Japanese and Chinese number pairs were not judged either, so their numbers are compared as written. The report marks these rows `parentheses: default` and `as written, not judged`, and shows both variants ([section 7](docs/REPORT.md#7-normalization)). A rule adopted later follows the tally, whichever way a rate moves.
- **Japanese Common Voice (`ja/cv`).** A few clips are too short for their reference text to have been read in full, judging by reference length against duration, and nearly all of such a clip's text counts as deleted for every system. They are scored as they are, with a note under every table that shows the slice. A build rule that excludes such clips is planned.
- **`a.m.` and `p.m.` in English.** Whisper's English normalizer leaves `p.m.` as two tokens where the references write `pm`, so on the English assistant slices part of the distance between systems is how each writes a time. A normalizer fix is planned, with today's behavior kept as a sensitivity row. Until then a note says so under every table that shows those slices.
- **Slices with few speakers.** The OpenSLR countries, the code-switching slices and one birthplace slice are marked `low-n`: they show a direction and never carry a headline claim, nor a pass or a fail from the gate.
- **FLEURS has no speaker IDs.** Its intervals resample sentences and are probably a bit too narrow.
- **Markets are not ranked against each other.** They hold different recordings, and a character error rate is never set beside a word error rate. One table sets a market beside English ([section 4](docs/REPORT.md#4-the-gap-to-english)): the two sides are different recordings, and the difference there has no interval.
- **Many slices, one interval each.** The gate reads each slice's own interval, and nothing is corrected for the number of slices looked at. Among this many, a fail or a pass can be chance.
- **Public test sets.** Newer models may have seen these test sets in training. Nothing here can rule that out.
- **Who the speakers are.** Where a slice's speakers differ from what its name suggests, a note says so under every table that shows it. The Spain-Spanish assistant requests, for one, were read mostly by speakers born elsewhere.

## Related work

MASSIVE-Agents, Speech-MASSIVE, VoiceAgentBench, Audio2Tool, VoiceBench and CS-FLEURS already study assistant requests, tool calls from speech, or code-switching; what this project adds is narrower: these markets, slices by accent and by code-switching, intervals that resample speakers, and a gate that can say "not enough data".

## Docs

| File | Contents |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | Results, generated by `make report` from the committed score files |
| [`docs/DESIGN.md`](docs/DESIGN.md) | The evaluation's architecture, the slice and split rules, the release gate, and the roadmap |
| [`docs/DATA.md`](docs/DATA.md) | Data sources, licenses, splits and the per-slice tables |
| [`docs/METRICS.md`](docs/METRICS.md) | How text is normalized, how errors are counted, the intervals and the release gate |
| [`recording/README.md`](recording/README.md) | The recording kit for the real-speech Japanese set |

Author: Albert Vasquez.
