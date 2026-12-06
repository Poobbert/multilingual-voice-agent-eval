# DESIGN

How the evaluation is put together, and why. [`METRICS.md`](METRICS.md) explains every scoring choice with an example, [`DATA.md`](DATA.md) describes each source and its license, and [`REPORT.md`](REPORT.md) holds the results.

## What is measured

A voice agent here is a narrow pipeline: a spoken request goes through speech recognition, and the transcript goes to a language model that answers with one tool call. A user notices whether the right thing happened, and an error rate alone cannot say which transcript errors matter. So the evaluation is built in layers.

1. **Speech.** Each recognizer transcribes every slice once. Transcripts are scored as word, character or mixed error rates, per market, accent and code-switching condition. This layer is built, and the report holds its results.
2. **Tool calls.** Every request is scored twice: from the reference text, and from each recognizer's transcript. The first shows what the language model loses on its own. The difference between the two is what speech costs. This layer is planned.
3. **A change and its gate.** A changed model is compared with its baseline on every slice, on the same recordings. A release gate with three outcomes says, slice by slice, whether a regression has been ruled out. The gate is built and has been run on two untuned systems. Its use on a fine-tuned model is planned.

Two rules hold in every layer. A number in the report is computed from stored results, never typed. And nothing is tuned on a test split: decoding settings, normalization rules and prompts are settled on dev, and a test split is transcribed once per system.

## Markets and slices

The markets are Japanese, Spanish by accent, Korean, French, Portuguese, Taiwan Mandarin, English as the control, and Mandarin–English code-switching. European and Brazilian Portuguese are reported apart and never pooled. Mainland Mandarin is included as a comparison only.

A slice is one source's recordings for one market or condition, such as `es/cv/mexico` (Common Voice Spanish from speakers who report a Mexican accent) or `zh-en/ascend/mixed` (code-switched utterances of ASCEND). `configs/slices.yaml` lists the slices, and `DATA.md` has their sources and counts.

The rules for a slice:

- **A minimum to be reported.** A slice is reported on its own only with at least 10 speakers and 200 utterances. Below that it is marked as insufficient data.
- **A cap.** A read-speech slice is capped at 1,000 utterances, sampled with a fixed seed and stratified by speaker. A slice of assistant requests is not capped: the request is the unit there, and a cap would throw requests away.
- **Duration bounds.** Utterances under 0.3 s or over 30 s are left out, and the number left out is recorded. Thirty seconds is the window of the Whisper models.
- **`low-n`.** A slice whose interval rests on fewer than 30 clusters is marked `low-n` wherever it appears. A bootstrap over so few clusters gives an interval that is too narrow, so such a slice shows a direction and carries neither a headline claim nor a pass or a fail from the gate.
- **Comparability slices.** A dataset's official test split, kept whole, is used only to set a result beside a published number. It never appears in the main tables.
- **Supplement slices.** Recordings that a source marks as not validated against their text are kept out of the reported slice and scored only for one extra row that includes them.
- **Names say what the text is.** A market's name is the locale of its text. Where the speakers differ from what the name suggests, a note says so under every table that shows the slice. The Spain-Spanish assistant requests, for example, were read mostly by speakers born elsewhere, and the two slices cut from them by the speaker's country of birth are labeled as a birthplace, never as an accent.
- **No ranking across markets.** Markets hold different recordings, so a market's rate is not ranked against another's. A character error rate is never set beside a word error rate.
- **References.** A transcript is scored against the source's raw reference text, passed through this project's own normalizers. A reference and a hypothesis always go through the same function.
- **New markets through config.** Adding a language or a market takes entries in `configs/slices.yaml` and no code.

## Splits and evaluation-only sources

The unit that must not leak differs by source, so each source has its own split design.

- **Speakers.** No speaker is in more than one of train, dev and test. The build asserts it for every source that has speaker IDs.
- **OpenSLR's Spanish sets** have no official splits. A seeded split gives each country 10 test speakers and 4 dev speakers; an ordinary percentage split would leave every country under the minimum.
- **ASCEND** is split by conversation. The two speakers of a conversation share a session and a topic, and in the official splits a test conversation has its partner's side in train. The official test split is kept as a comparability slice.
- **Common Voice** uses its official splits, which assign whole speakers.
- **FLEURS** has no speaker IDs. Speaker disjointness cannot be shown for it, so it is evaluation-only, and its intervals resample sentences.
- **Assistant requests** come from MASSIVE-Agents, which has no dev split. Dev is a seeded fifth of the distinct request IDs, spread across functions, and the same IDs in every market. The requests are the same sentences translated, so tuning on a request in one language and reporting it in another would leak. Requests that share a text are kept together for the same reason.
- **Speech-MASSIVE and SLURP** supply real speech for those requests. Their dev recordings are the recordings of the dev requests, carved out of each source's test split, so dev and test share speakers. That is accepted only because both sources are evaluation-only.
- **Evaluation-only** means nothing is ever trained on the source. FLEURS, Speech-MASSIVE and SLURP are evaluation-only, and the build refuses a training record from any of them.
- **Training data,** when a fine-tune is built, must be speaker-disjoint from every test set, and any training utterance whose normalized text appears in a test set is removed.

## Systems and decoding

The recognizers are Whisper small, large-v3 and large-v3-turbo, and Qwen3-ASR 0.6B and 1.7B. Whisper small stands for a model that could run on a phone. Qwen3-ASR's package pins dependencies that the main environment cannot share, so it runs in an environment of its own, driven by a worker process.

- **Greedy decoding for every system.** Two of the backends expose nothing else, so a beam setting could not be shared. What greedy gives up is measured once, on dev, as an experiment; a decoding variant is refused on a test split.
- **The language is given by default.** Each slice has a decode language. Every code-switching slice is decoded as Chinese, the English-tagged one included: the tag is a gold label that a deployed system would not have. One further run lets a recognizer detect the language, to show the other side.
- **Transcribe once, score many times.** Raw hypotheses are stored and scored again whenever a normalization rule changes. Every score file records the normalizer and metric versions behind its numbers.
- **One kept run per model, split, language mode and slice.** Kept runs live in `results/runs/`, deliberate variants in `results/experiments/`, paired comparisons of two kept runs in `results/comparisons/`, and everything else in `results/scratch/`, which git ignores.
- **A run's identity** is a fingerprint of everything that can change a transcript, the batch size included: the same recordings in different batches do not always give the same transcripts.
- **Runs resume.** A killed run picks up where it stopped and transcribes no recording twice.
- **Transcripts made elsewhere** can be scored against the same lists with `asr-eval import-hyps`.

## Scoring in brief

`METRICS.md` has the detail. In outline:

- Each language has a normalizer, and one aligner serves word, character and mixed error rates. Rates are corpus-level: total errors over total reference tokens.
- Two normalization choices can go either way: whether words in parentheses count, and whether numbers are compared as digits. Each is frozen per language from what a person heard or read on dev, never from which variant gives the lower rate, and it is the same for every system. The other variant is always reported beside it. Where nobody has judged, the default stands and the report marks it.
- Japanese is reported at the surface and at the reading level, which removes the difference between kanji and kana spellings of a word.
- Intervals are 95% percentile bootstrap intervals from 10,000 resamples of clusters: speakers, sentences for FLEURS, conversations for ASCEND.
- Two runs on the same recordings are compared with a paired bootstrap that uses the same resamples for both.

## Runs and result files

A run is one model over a set of slices of one split, in one language mode.

- **`run.json`** records what the run is: the model and its pinned revision, the backend and its versions, the decoding settings, each slice's list by its hash, and one entry per session with its timings, peak memory and the GPU's load before and after.
- **`hyps.jsonl`** holds one line per recording with the raw hypothesis. It stays on the machine that made it.
- **`scores.json`** holds, per slice, a row for the headline metric and a row for each variant that stands beside it, each with its rate, interval, error counts and n. It holds no recording ID, no speaker ID and no timestamp, so scoring the same hypotheses again gives the same bytes.
- **A comparison file** holds, for two kept runs and each slice they share, both rates, the difference and the relative change with their paired intervals, and the gate's outcome when it was asked for.
- **Speed is quoted only from a clean run:** one session, with nothing else working the GPU at its start or its end. A run records every reason not to trust its timings.

The report is generated from the committed score and comparison files alone. It refuses inputs scored under other rules or versions than today's, and it refuses to print a rate that differs more than twofold from a published one unless the difference is explained beside it.

## Reading a result

Every table of the report gives n beside a rate: utterances, clusters and hours. A few marks recur.

- **`low-n`:** the interval rests on fewer than 30 clusters. Direction only.
- **`parentheses: default`:** nobody has judged by ear whether this language's parenthesized words are spoken, so they are dropped by default. The sensitivity tables give the rate with them kept.
- **`as written, not judged`:** the language has a number step, but too few of its dev pairs were read to adopt it, so numbers are compared as written.
- **`as written ‡`:** the language has no number step at all, so its rate includes digits-against-words differences that other languages have had removed.
- **`decoded as zh`:** the slice was transcribed with Chinese given as the language, whatever its own tag.
- **A slice note** is a sentence about who the speakers are, or about a known fault of the data, that has to be read with the slice's numbers. It stands under every table that shows the slice.

## The release gate

The gate is a non-inferiority test per slice, with three outcomes. It reads the relative change in error rate from baseline to candidate, where positive is worse, with its paired interval, against a margin of 5%. For task success the margin is 2 points of absolute change.

- **PASS:** the interval rules out a regression larger than the margin. Its upper end is at or below the margin.
- **FAIL:** the interval excludes zero on the worse side, and the change itself is beyond the margin.
- **INCONCLUSIVE:** anything else, and every `low-n` slice. The slice is shown with its interval, its n, and a rough estimate of the number of clusters that would settle it.

There are three outcomes because "no significant regression" on a small slice is not evidence of no regression. A slice with a wide interval has not been cleared, and the gate says so.

The overall verdict is SHIP when the target market improves with an interval clear of zero on at least one of its slices that is not `low-n`, and no slice fails. Inconclusive slices do not block it; they are listed as open risks. Anything else is HOLD.

One limit is known and stated: each slice is judged on its own interval, and nothing is corrected for the number of slices. Among a few dozen slices a single pass or fail can be chance, so a verdict is read with the whole table.

## What is committed

No audio and no transcript from any dataset is in the repository. Committed are lists of recording IDs with durations, split assignments, and score files that hold rates, intervals and counts with no recording ID. Hypotheses are not committed, which is why paired comparisons are committed as files. Where a source's terms keep a per-speaker attribute from being redistributed, a list that would reveal it is built locally, and only its rule, its counts and its checksum are committed. `DATA.md` has the terms of each source.

## Roadmap

Everything in this section is planned. None of it has code or a result yet.

### End-to-end tool calling

Each request of a market goes to a language model with the benchmark's function definitions, once as reference text and once as each recognizer's transcript. The scores are function accuracy, argument F1 after argument normalization, and exact call match. Per market this gives the language-model gap (what is lost from perfect text), the speech cost (the paired difference between text and transcript), and a check of which speech metric predicts that cost best. Markets hold different request sets, so each is set beside English on the requests the two share, and markets are compared by that paired gap only.

### Synthetic speech and its calibration

Japanese, Taiwan Mandarin and Mexican Spanish have no real assistant-style speech. For them the requests are synthesized with an open text-to-speech model, in several voices per market. Synthetic speech is trusted only as far as it is measured: the same requests are synthesized for the markets that do have real recordings, and the bias and the rank agreement between synthetic and real give a trust band that is stated beside every result resting on synthetic speech. A small set of real Japanese recordings from recruited native speakers serves as a further check; the recording kit for it is in `recording/`.

### Error analysis with a language-model judge

A judge model sorts each transcript error into a fixed set of categories and rates whether it changes what an assistant would do. It is validated twice: against labels from people, a native speaker for Japanese, and against outcomes, by checking that the errors it rates as severe are the ones that make a request fail.

### A targeted fine-tune

The market where speech costs most, with its interval clear of zero and with enough speaker-disjoint training audio, is the target. The phone-sized recognizer is fine-tuned on that market's own source, either in full or with a LoRA adapter. The result is evaluated on every slice and passed through the release gate, to show what the fix gains in the target market and what it costs elsewhere.

### On-device quantization

The same recognizers are converted and quantized for Apple silicon and run on the same test lists. The transcripts come back through `asr-eval import-hyps`, and each market gets the change from the full-precision result with a paired interval, alongside speed, memory and model size. The question is whether quantization costs some markets more than others.
