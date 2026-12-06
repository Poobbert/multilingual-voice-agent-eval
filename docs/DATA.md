# DATA

Where each dataset comes from, its license, how it is split, and what this repo commits. [`DESIGN.md`](DESIGN.md) gives the rules for slices and splits.

`uv run asr-eval data summary` writes the tables between the `data-summary` markers from `manifests/build_report.json`; don't edit them by hand. Per-slice numbers live only in those tables.

## Rebuilding the data

```bash
uv run asr-eval data download --dry-run   # what will be fetched, its size and status
scripts/data_download.sh fleurs           # long jobs run in the background, logging to logs/
scripts/data_download.sh openslr
scripts/data_download.sh ascend
scripts/data_download.sh common_voice     # needs MDC access (below)
scripts/data_download.sh speech_massive   # needs Hugging Face access (below)
scripts/data_download.sh slurp            # about 35 minutes: Zenodo throttles each connection
uv run asr-eval data download massive_agents   # tool-call requests: text only, small
uv run asr-eval data build                # manifests and the 16 kHz FLAC audio cache
uv run asr-eval data check                # every integrity rule, on the manifests and the audio
uv run asr-eval data requests             # request lists, the dev subset, counts by market
uv run asr-eval data summary              # regenerates the tables below
```

- **Pinned and resumable.** Every download is pinned in `configs/slices.yaml`: a Hugging Face commit, and a size plus a checksum for each file: md5, SHA-256, or the git blob SHA-1 for Hugging Face files kept outside LFS. A file is used only after it matches its pin. An interrupted download resumes where it stopped.
- **Disk space.** On WSL the real limit is `/mnt/c`, the drive that holds the Linux virtual disk; Ubuntu's own `/` overstates free space. Every download, the audio cache and Common Voice extraction check that the tighter of the two keeps 20 GB free afterward, and stop with a message if not. `uv run asr-eval doctor` shows both. In total, the downloads need about 115 GB.
- **Deterministic.** The build makes every seeded choice (speaker splits, caps) by ranking items on sha256 of the seed and the item, so a rebuild on any machine gives the same manifests. After a build, `git diff manifests/` should be empty.
- **Common Voice access.** It comes from Mozilla Data Collective (MDC):
  1. Create an account and complete your profile.
  2. Accept the terms on each dataset's page: [Spanish](https://mozilladatacollective.com/datasets/cmu5kitx700pemi073feoiqqu), [Japanese](https://mozilladatacollective.com/datasets/cmu5xbhnf00fmnq07z9p3aa70), [Chinese (China)](https://mozilladatacollective.com/datasets/cmu5lcunh00qimh078sdd5so8), [Chinese (Taiwan)](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u).
  3. Create an API key at <https://mozilladatacollective.com/profile/credentials> and put it in `.env` as `MDC_API_KEY`.
- **Speech-MASSIVE access.** Its test set is a gated Hugging Face dataset:
  1. Sign in at <https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test> and accept the access conditions. This shares your username and email with the dataset's authors.
  2. Put a read token from <https://huggingface.co/settings/tokens> in `.env` as `HF_TOKEN`. A fine-grained token also needs "Read access to contents of all public gated repos you can access".
  3. The repo hides its file checksums from accounts without access, so they could be pinned only after step 1.
- **Common Voice v27.0 may disappear.** MDC makes older Common Voice versions private when a new one ships, and v27.0 is pinned here. Once it's gone, reproducing these manifests means asking commonvoice@mozilla.com for v27.0.

## What is committed, and why the licenses allow it

| Source | License | Committed | Never committed |
|---|---|---|---|
| FLEURS | CC BY 4.0 | utterance IDs (file names), durations | audio, transcripts |
| ASCEND | CC BY-SA 4.0 | utterance IDs, speaker IDs, durations, the speaker-to-split table | audio, transcripts |
| OpenSLR 61, 71–75 | CC BY-SA 4.0 | utterance IDs, speaker IDs, durations, the speaker-to-split table | audio, transcripts |
| Common Voice 27.0 | CC0 1.0, plus the MDC terms | clip IDs, durations; the Spanish lists are sorted into seven accent regions, an exception to the rule on speaker attributes (below); the accent map, with Common Voice's predefined labels in clear and every typed label as a SHA-256 | audio, transcripts, client_ids (speaker IDs), any accent label a contributor typed |
| MASSIVE-Agents | CC BY 4.0 | request IDs, each one's gold function and its split (`manifests/requests/`); the anchor set's reading lists as speaker codes and request IDs (`manifests/anchor/`) | request text, gold arguments |
| Speech-MASSIVE (test) | CC BY-NC-SA 4.0 | recording IDs and durations, each list marked with the license and attribution; for the two birthplace slices, only the rule, the counts and a checksum of each list | audio, transcripts, participant IDs, per-speaker attributes (which includes the two birthplace lists) |
| SLURP | audio CC BY-NC 4.0, text CC BY 4.0 | recording IDs and durations, each list marked with the license and attribution, in two lists by a speaker code that SLURP itself publishes | audio, transcripts, speaker codes |

- **No audio and no transcripts are committed for any source.** The committed files are `manifests/slices/<slice>/<split>.tsv` (ID, speaker, duration), `manifests/splits/*.tsv` (which speakers went to which split), `manifests/requests/<market>.tsv` (request ID, gold function, split), `manifests/anchor/lists.tsv` (speaker code, request ID) and `manifests/build_report.json` (counts). A short list of IDs is not a substantial part of any dataset.
- **What is never redistributed** from Speech-MASSIVE, SLURP, and Common Voice under its terms: the audio; anything the speech could be rebuilt from; transcripts taken from the dataset; participant IDs; and per-speaker attributes. A recording's ID and duration are none of these, so they are committed. A list that says something about each recording's speaker is a per-speaker attribute, so it is withheld: built locally, with its rule, its counts and a checksum in git. The table "Lists that are not committed" below names them.
- **Examples are invented.** Test fixtures and the examples in the docs never quote a dataset's reference or request text. When the data shows a quirk worth a test, a new sentence with that quirk is written.
- **Attribution.** CC BY and CC BY-SA require it. The generated Sources table below gives each source's license and citation, from `configs/slices.yaml`. The files derived from the CC BY-SA sources (the ASCEND and OpenSLR manifests and split tables) are shared under CC BY-SA 4.0.
- **Each source's terms, as read on 2026-12-03.** Committing a list is redistribution, so each source's own page was read and set against what is committed.
  - **FLEURS:** its card says CC BY 4.0. Committed: file IDs and durations. Allowed with attribution.
  - **OpenSLR 61, 71–75:** each page says Attribution-ShareAlike 4.0 International, © 2018, 2019 Google, and the `LICENSE` file is that license. Committed: utterance IDs, speaker IDs with country and gender, durations. Allowed; those files are shared under CC BY-SA 4.0.
  - **ASCEND:** its card says CC BY-SA 4.0. Committed: utterance IDs, speaker IDs, durations, the split table. Allowed; shared under CC BY-SA 4.0.
  - **MASSIVE-Agents:** its card holds only the license, CC BY 4.0. Committed: request IDs, each one's function, its split. Allowed with attribution.
  - **Speech-MASSIVE:** both cards say CC BY-NC-SA 4.0. The test repo's gate asks an account to share its contact information; its card, read with the account that accepted, sets no condition beyond the license. Committed: recording IDs and durations, each list marked with the license and the attribution, and counts of speakers by group in the tables below. Allowed for non-commercial use, under the same license.
  - **SLURP:** its README and `LICENSE.txt` say text CC BY 4.0 and audio CC BY-NC 4.0; the Zenodo record of the audio says "Other (Non-Commercial)". The recording names and the speaker code that tells native from non-native are in the text release (`dataset/slurp/metadata.json`). Committed: recording names and durations in two lists by that code, each marked. Allowed.
  - **Common Voice:** the next item: what its terms say, and the exception made for its accent lists.
- **Common Voice.** The MDC terms say: "It is forbidden to attempt to determine the identity of speakers in the Common Voice datasets. It is forbidden to re-host or re-share this dataset."
  - **The terms as read on 2026-12-03.** The dataset's page: CC0 1.0, the two sentences above, and "By downloading this data you agree to not determine the identity of speakers in the dataset." Mozilla Data Collective's terms of service (last updated 2026-10-28) forbid copying a dataset "or portion thereof" to reproduce it "in whole or in substantial part" or to make it available on another platform, and say a derivative dataset must not contain personal data. Neither text names lists of clip IDs, lists sorted by accent, or accent labels.
  - Clip IDs and durations are a small, non-substantial part of the dataset, so they are committed.
  - **The accent lists are a documented exception to this repo's own rule.** The rule above withholds any list that says something about each recording's speaker, and the 14 lists of `es/cv/<accent>` (seven regions, dev and test) say what accent a clip's speaker reported. They stay committed all the same. Contributors chose to attach an accent to their clips, and Common Voice releases it per clip. The lists sort opaque clip IDs into seven broad regions, with no speaker ID, no audio and no text. And the IDs let someone find the same clips after v27.0 is withdrawn. The birthplace lists of Speech-MASSIVE stay withheld. If Mozilla or a contributor objects, the accent lists come out.
  - **No text a contributor typed is in this repo.** `configs/cv_accents.yaml` keeps in clear only the 11 accent labels Common Voice predefines for Spanish. Every label a contributor typed is there as its SHA-256, and the build hashes a label that is not predefined before it looks it up. A digest hides nothing from someone who holds the dataset, who has the labels already; what it does is keep the contributors' own words out of this repo. A check before each release refuses a map with a typed label in clear, and searches every file for the longer typed labels of the local copy.
  - client_ids are pseudonymous personal data, so they stay local: the build reads them from your own copy of the TSVs. The committed lists leave the speaker column blank, and the summary shows speaker counts only.
  - Nothing in this repo tries to identify a speaker.

## Sources

### FLEURS

- **What:** read Wikipedia sentences (FLoRes) in 102 languages. Used here: `en_us`, `es_419`, `ja_jp` and `cmn_hans_cn`, plus `ko_kr`, `fr_fr` and `pt_br` (added through config only), dev and test only. `pt_br` is Brazilian Portuguese; MASSIVE and Speech-MASSIVE are European Portuguese, and the two are never pooled.
- **Version:** [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) at commit `70bb2e84b976b7e960aa89f1c648e09c59f894dd` (2026-05-15).
  - That commit replaced the loading script with parquet files. The raw `data/<lang>/{dev,test}.tsv` and `audio/{dev,test}.tar.gz` files used here are byte-identical to the earlier commits.
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`.
- **Split:** the official dev and test splits. FLEURS is evaluation-only: its train split is never downloaded, and no FLEURS audio goes into training.
- **Speakers:** FLEURS publishes no speaker IDs.
  - `speaker_id` stays empty, never a stand-in.
  - The column `id` is the sentence ID, shared by every recording of a sentence. The bootstrap and the cap use it instead of a speaker (`docs/METRICS.md` explains the CI caveat).
  - The disjointness check is skipped and logged.
  - The 10-speaker minimum can't be checked, so FLEURS slices need only the 200 utterances.
- **Quirks:**
  - The TSVs have no header, and their text contains unescaped quotes, so lines are split on tabs, never parsed as CSV.
  - References come from `raw_transcription`. The `transcription` column is a partial normalization that still has punctuation and digits.
  - The WAVs are 32-bit float; the cache stores 16-bit FLAC, as Whisper's own loader would.
  - A few dev and test clips run over 30 s, despite the paper. The duration bounds exclude them, and the tables count them.
  - The recordings are quiet. The cache keeps their level as is, since it only resamples and requantizes.

### OpenSLR 61, 71–75: Latin American Spanish by country

- **What:** Google's crowdsourced, high-quality read speech, recorded the same way in every country:
  - Argentina (SLR61), Chile (71), Colombia (72), Peru (73), Puerto Rico (74), Venezuela (75).
  - Per country: per-gender zips of 48 kHz 16-bit mono WAVs, plus `line_index_<gender>.tsv` files.
- **Version:** the files on <https://www.openslr.org/resources/61/> and so on, each pinned by the md5 from that resource's `checksum.md5`. Mirrors: openslr.trmal.net, openslr.elda.org.
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`.
- **Speakers:** the speaker ID is the file ID minus its last field: `arf_05679_01463815283` belongs to speaker `arf_05679`.
  - The 5-digit number alone repeats across countries and genders, so the prefix stays.
  - A maintainer confirmed the ID layout in google/language-resources issue 47.
- **Split:** there are no official splits. Each country gets a seeded, gender-stratified, speaker-disjoint split:
  - 10 test speakers, 4 dev speakers, and everyone else in train;
  - `manifests/splits/openslr_speakers.tsv` records the result.
  - An 80/10/10 split would have left every country below the 10-speaker minimum in test.
- **Puerto Rico** has too few speakers for a test split, so all of it is train and `es/slr/pr` is marked insufficient data.
- **Excluded:** three SLR61 IDs (`arf_02485`, `arf_03398`, `arf_04311`) read only weather messages. Their rows duplicate SLR61's separate weather corpus byte for byte, so they are dropped before the split.
- **Quirks for normalization:**
  - Some Venezuelan transcripts contain text-to-speech markup such as `a_letter` and `he_es`.
  - Puerto Rican transcripts open questions with `¿` but never close them.
  - A few lines end in spaces.
- **Training data:**
  - The paper says about 30 sentences were read by every speaker in every country, and many other sentences recur across countries.
  - So the rule that drops training utterances whose text appears in any test set removes a large share of OpenSLR's training data.

### ASCEND: Mandarin–English code-switching

- **What:** spontaneous conversations between pairs of bilingual speakers in Hong Kong. Each utterance is tagged `zh`, `en` or `mixed`.
- **Version:** [`CAiRE/ASCEND`](https://huggingface.co/datasets/CAiRE/ASCEND) at commit `737e9800ae31be9932ba8464c80366559bd28424`, as parquet files with embedded 16 kHz WAVs.
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`.
- **Split:** our own split by conversation. The official split doesn't work for this evaluation:
  - its test split has too few speakers for the reporting minimum (see `zh-en/ascend-official` in the tables below);
  - in every test and validation conversation, the partner's side is in train.
- **How we split:**
  - A conversation is two adjacent speaker slots in the file names.
  - A few people took part twice, which links some conversations into groups. The ASCEND notes below name them.
  - Test gets the official-test speakers' conversations plus `test_pairs` seeded two-person conversations; dev gets `dev_pairs` seeded ones (both in `configs/slices.yaml`); train gets the rest. The ASCEND notes below list the units in each split.
  - Speakers and conversations are disjoint across splits, and `manifests/splits/ascend_speakers.tsv` records the result.
- **The official test split** is kept as `zh-en/ascend-official`, for the comparison with published numbers only. It has no thresholds and is not a reported slice.
- **Quirks:**
  - Group speakers by `original_speaker_id`, never by the `spk` number in a file name: that is a conversation slot, not a speaker.
  - The `id` column restarts in every split, so the utterance ID is the audio file name.
  - Transcripts have no punctuation, but contain `[UNK]` tokens and inconsistent casing.

### MASSIVE-Agents: tool-call requests

- **What:** MASSIVE's assistant requests recast as function-calling tests: each request has one gold call, a function and its arguments. Text and gold calls only, no audio.
- **Version:** [`AmazonScience/massive-agents`](https://huggingface.co/datasets/AmazonScience/massive-agents) at commit `b6156972182bdf34e68c5b5dfbfe6d30db82f104`, read as raw JSON lines. Each file is pinned by size and checksum in `configs/slices.yaml`.
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`.
- **Which set:** the repo has two folders. This project uses the full one. The other is a sample of about 190 requests per locale, drawn from the full set.
- **Markets:** the ones listed under `sources.massive_agents.markets`. Adding a market means pinning its two files and adding it to that list.
- **Split:** every request comes from MASSIVE's test split, and there is no dev split. So dev is drawn here: a seeded fifth of the distinct MASSIVE IDs of the seven markets, spread across functions. An ID is dev in every market or in none, because it is the same request everywhere. The draw uses a fixed list of markets (`dev_markets` in `configs/slices.yaml`), so a market added later takes the same IDs and can't move it. `manifests/requests/<market>.tsv` records each request's split. Some requests have the same text under different IDs; those IDs are kept together, all dev or all test, so no test request has the text of a dev request.
- **Markets do not share one request set.** Each market keeps its own subset of the test requests, so the same MASSIVE ID is the same request in every market that has it, but few requests are in every market. The generated table "Tool-call requests by market" gives the counts. So a market is compared with English on the requests both have, never by raw success (`docs/METRICS.md`).
- **Gold calls:**
  - Each argument has a list of acceptable values.
  - An empty string in that list means the argument may be left out.
  - Some acceptable values are defaults the request never says, such as "now".
- **Checks in code:** the two files of a market agree row by row; IDs are unique within a market; every gold call names exactly one defined function; the function definitions are identical in every row and every market.

### Speech-MASSIVE (test): real speech for the requests

- **What:** crowd recordings of MASSIVE's test requests in 12 locales, with speaker metadata. Used here for the markets that also have tool-call requests: es-ES, fr-FR, ko-KR and pt-PT. It has no Japanese, no Chinese and no English.
- **Version:** [`FBK-MT/Speech-MASSIVE-test`](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test) at commit `2e6d34fb35e3ac7021980fb018e7894b151a5c8e`, as parquet files per locale with embedded 16 kHz WAVs. Its dev and train splits live in a second repo, `FBK-MT/Speech-MASSIVE`, where the dev split is named `validation`.
- **Slices:** `es-es/smassive`, `fr-fr/smassive`, `ko-kr/smassive` and `pt-pt/smassive`. A slice holds the validated recordings of its market's tool-call requests, so speech and tool calls are scored on the same utterances. Every request of these four markets has a recording. The recordings of other test sentences are counted in the notes below and are in no slice. The slices are not capped: the request is the unit, and a cap would throw requests away.
- **`es-es/smassive` is Spain-Spanish wording read mostly by speakers born elsewhere.** "es-ES" names the text the speakers were shown. The table "speakers by country of birth" below shows who read it.
- **Two slices by birthplace:** `es-es/smassive/born-mexico` and `es-es/smassive/born-spain` are the recordings of `es-es/smassive` whose speaker was born in that country, by the speaker metadata. That is a birthplace, not an accent claim, and the wording is Spain's in both. The Spain-born slice is `low-n`. Their lists are not committed: a list would say where each recording's speaker was born. They are built locally from the rule in `configs/slices.yaml`, and the generated tables give their counts and checksums.
- **Split:** dev and test both come from this test split. A recording is in dev when its request is in the dev subset. So dev and test share speakers; the build logs that instead of refusing it, because nothing trains on this source (`docs/METRICS.md`).
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`.
- **Evaluation only.** The license is non-commercial and this is the test instrument: no Speech-MASSIVE audio goes into training, and nothing derived from its audio or transcripts is redistributed.
- **Speakers:** `speaker_id` looks like a crowd-platform participant ID and comes with age, sex, ethnicity, nationality, countries of birth and residence, and first language. The IDs stay local, as for Common Voice: the committed lists leave the speaker column blank.
- **Two flags, two rules** (`docs/METRICS.md` explains):
  - `is_transcript_reported` (a speaker found the text itself wrong): these recordings stay in the reported slices. The flag is in every manifest line, so each market can get one extra row without them.
  - `is_validated` false (the audio may not match the text): these recordings are left out of the reported slices. They are in the supplement slices `es-es/smassive/unvalidated` and `fr-fr/smassive/unvalidated`, for one extra row with them included. The other two markets have none.
  - The table "flagged recordings by market" below counts both, per market and split.
- **Who the speakers are:** the three tables below give speakers and recordings by country of birth, first language and country of residence. The market label matches the speakers for pt-PT. It does not for es-ES. fr-FR is mostly France-born with a Canada-born group. ko-KR speakers were mostly born in Korea, and nearly all live abroad. fr-FR and ko-KR get no slice of their own for this: the Canada-born group is under the reporting minimum, and too few ko-KR speakers live in Korea. Each market's note is stated beside its results (the generated list "Notes that go with a slice's results").

### SLURP: real English speech for the control market

- **What:** recordings of the assistant requests that MASSIVE's English text was built from. `slurp_id` is MASSIVE's utterance ID, and SLURP's test split is MASSIVE's.
- **Version:** text and speaker codes from [`pswietojanski/slurp`](https://github.com/pswietojanski/slurp) at commit `8eb16545762be97ace75334109d73824217311f1`; audio from [Zenodo record 4274930](https://zenodo.org/records/4274930) (`slurp_real.tar.gz`, pinned by Zenodo's md5). Zenodo throttles each connection, so the archive is fetched as parallel byte ranges.
- **License and citation:** in the generated Sources table below. The audio is CC BY-NC 4.0 and the text CC BY 4.0.
- **Evaluation only**, never redistributed, as for Speech-MASSIVE. Speaker codes stay out of git.
- **Only recordings marked correct.** Each recording has a `status` in `test.jsonl` and again in `metadata.json`. The adapter uses a recording only when both say `correct`, and the notes below count the others.
- **Headset only.** Each prompt was recorded on a close-talk headset and on distant microphones. Only the headset recordings (`-headset` in the file name) are extracted and used.
- **Slices:** `en/slurp/native` and `en/slurp/nonnative`, the headset recordings of the en-US tool-call requests. A speaker code says whether English is the speaker's first language. For some speakers it gives neither that nor gender, and their recordings are in no slice. Neither is capped. Both lists are committed: the speaker code is in `metadata.json` in SLURP's own public repository, so the lists say nothing SLURP doesn't.
- **Why not en-US:** nothing says where the speakers are from, and the text uses British spellings.
- **Split:** as for Speech-MASSIVE: a recording is in dev when its request is in the dev subset, so dev and test share speakers.
- **Reference text:** SLURP's own sentence, which is what the speaker was shown. MASSIVE respells some of these sentences ("p. m." for "pm", "color" for "colour"), so a request's text and its recording's reference can differ; the notes below count them.
- **Recording conditions differ from Speech-MASSIVE's:** one headset setup here, crowd workers' own devices there. A difference between the English control and another market's real speech is partly a difference in recording conditions.

### Common Voice 27.0: Spanish by accent, Japanese, Chinese (China), Chinese (Taiwan)

- **What:** crowdsourced read sentences.
  - Spanish is split by the speaker's self-reported accent.
  - Japanese (`ja/cv`) and Chinese (`zh/cv`) give each language a second source.
  - Chinese (Taiwan) is `zh-tw/cv`, the Traditional-script market.
- **Version:** release `cv-corpus-27.0-2026-09-11` from Mozilla Data Collective, one archive per locale, each pinned by SHA-256 in `configs/slices.yaml`.
- **License and citation:** in the generated Sources table below, from `configs/slices.yaml`. The MDC terms are quoted above.
- **Split:** the official train, dev and test splits. Common Voice's split tool assigns whole speakers to one split, and the build asserts that.
- **Accents:**
  - Speakers choose one or more accents from their profile, or type their own. `configs/cv_accents.yaml` maps every label to a bucket, and a label it doesn't know stops the build. The predefined labels are there in clear; a typed label is there only as its SHA-256 (above), so adding one means adding the digest that `asr-eval data accents es` prints beside it.
  - Spain's four predefined labels are merged into two regions: north (Norte and Centro-Sur peninsular) and south (Sur peninsular and Islas Canarias).
  - Free-text labels follow one rule: a label gets a region only when it names a country or area inside exactly one predefined bucket, by the predefined labels' own country lists.
    - Generic "Colombia" is andino, since only "Colombia caribeña" is Caribbean.
    - Venezuela and Panamá are caribe.
    - Everything else is `other`: neutral, non-native and ambiguous labels, the US, and Spain's bilingual regions (Catalonia, Valencia, the Balearics, Galicia), which the predefined Spain lists leave out.
  - `es/cv/chileno` doesn't reach the reporting minimum. It has no natural neighbor to merge with, so it is marked insufficient data, and its train split stays available.
  - A clip whose labels point to two or more regions counts as `multiple` and is left out of the accent slices.
  - Labels are self-reported and many clips have none, so an accent gap can come down to a few speakers. The speaker-level CIs exist for that reason.
- **Quirks:**
  - The split TSVs come after all the clips in each archive. So `data download` reads each archive once, for the TSVs. The build reads it again for only the dev and test clips its slices use, never the whole archive.
  - The archives are kept after extraction, since v27.0 may go private.
  - Fields are never quoted, and a sentence can start with `"`.
  - Audio is MP3 at 48 or 32 kHz.

## Source verification

What each source or tool was expected to be, what it turned out to be, and how that was checked, as of 2026-11-13. Some rows concern tools for planned work. "Read from the source" means the files or the page were fetched and read for this project. "Per a web read" means the page was read through a web search and not checked again against the source's files.

| Item | Expected | What is true | How it was checked |
|---|---|---|---|
| MASSIVE-Agents: where and license | `AmazonScience/massive-agents`, CC BY 4.0 | Correct. Its README is empty apart from the license. | Read from the source (commit `b615697`) |
| MASSIVE-Agents: split | "Confirm which MASSIVE split it was built from" | MASSIVE's test split only, in all seven markets. No dev split. | Compared every ID and text with MASSIVE 1.1 |
| MASSIVE-Agents: IDs and text | "Confirm its IDs map to MASSIVE utterance IDs" | They do. The request text is MASSIVE's `utt` unchanged, and the gold function is MASSIVE's intent. | Same comparison |
| MASSIVE-Agents: size | "About 900 requests per locale" | An average only. Counts differ several-fold by market, and very few requests are in every market (generated table below). | `asr-eval data requests` |
| MASSIVE-Agents: arguments | "55 functions, 286 arguments" | 55 functions. The files hold 200 function-argument pairs under 53 argument names. The paper gives both 286 and 200. | Counted in the files; the paper per a web read |
| MASSIVE-Agents: two sets | Not mentioned | A full set and a sample of about 190 requests per locale. The sample is a subset of the full set, and its IDs differ from market to market, so it is no shared set either. The paper's headline numbers use the sample. | Compared both folders for the seven markets; the paper per a web read |
| MASSIVE-Agents: published scores | Best model about 34% exact match on average, 57% in English | Confirmed for the sample set (the paper's Table 2). | Per a web read |
| MASSIVE-Agents: 30 English failures | "Look at 30 English failures before trusting the metric" | Deferred to the tool-call stage: it needs tool-call runs. The gold format was checked instead (see the source's section above). | – |
| MASSIVE | Has `es-ES` and no `es-MX` | Correct: 52 locales, with `es-ES`, `pt-PT`, `zh-CN`, `zh-TW` and `ja-JP`. | Listed the 1.1 archive |
| Speech-MASSIVE: format | "A loading-script dataset" | Wrong: plain parquet files per locale. | Read from the source |
| Speech-MASSIVE: access | Not mentioned | The test repo is gated, and hides its checksums from accounts without access. Access was granted on 2026-11-14; the four markets are pinned and built. | Read from the source |
| Speech-MASSIVE: content | 12 locales, speaker metadata, a flag for reported transcripts, CC BY-NC-SA 4.0 | Correct. No Japanese, Chinese or English. | Dataset card |
| Qwen3-TTS: license and languages | Apache-2.0, ten languages | Correct: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian. No Turkish or Vietnamese. | Model card |
| Qwen3-TTS: voices | "Preset voices and voices designed from a text description" | Nine presets: five Chinese (two of them dialects), two English, one Japanese, one Korean. None is Spanish, French or Portuguese, and none is Taiwanese. Other voices have to be designed. | Model card |
| Qwen3-TTS: output license | "Confirm the license covers redistributing its output" | No restriction on generated audio was found in the license, the README or the model cards. | Per a web read (a keyword search, so an absence finding) |
| Qwen3-TTS: dependencies | "Check whether its dependencies clash with the Whisper stack" | `qwen-tts` pins exact versions of transformers and accelerate, so it gets its own dependency group. It recommends flash-attn, a heavy dependency that this project does not take on by default. | PyPI metadata per a web read; the same versions installed in a throwaway environment |
| Qwen3-TTS: VRAM and speed | "Check the install, VRAM, speed" | It installs and runs without flash-attn. The 1.7B preset-voice model took about 5 GB of VRAM. A batch of five Japanese requests took about as long as the audio it produced; one request at a time was about four times slower. Output is 24 kHz. | Ran it on five requests, outside the project's environment. The designed-voice model was not run |
| Common Voice zh-TW | Download v27.0 now | v27.0 was still listed. It is pinned, downloaded and built as `zh-tw/cv` (2026-11-14). | MDC's listing; the download |
| `mlx-whisper` | "Check that greedy decoding with a forced language and no timestamps can be matched" | It decodes greedily only (no beam search). Its defaults differ from transformers and must be set: `temperature=0.0`, `condition_on_previous_text=False`, `without_timestamps=True`, `language`. The quantize flag is `--q-bits`; the README's `--q_bits` is not accepted. | Per a web read of the repo. Not run: MLX needs Apple silicon |
| Turkish, Vietnamese, Korean text | `str.lower()` is wrong for Turkish `I` and `İ`; Vietnamese needs NFC; Korean spacing varies | Confirmed in Python 3.12. | Ran it |
| Japanese readings | fugashi with unidic-lite picks one reading per word | Confirmed, and it prefers some formal readings: 明日 comes out as *asu*, not *ashita*. | `asr_eval.normalize.ja_reading` and its tests |
| CS-FLEURS | "Check which pairs have real speech and what the license is" | CC BY-NC 4.0. Real read speech is the `read/test` folder only: 14 language pairs with English, Japanese and Spanish among them. The rest is synthetic. | Repo listing; the paper per a web read |
| Prior work | VoiceAgentBench, Audio2Tool, VoiceBench exist | All three exist (arXiv 2510.07978, 2604.22821, 2410.17196). | Per a web read |
| Portuguese and Spanish variants | FLEURS is `pt_br` and `es_419`; MASSIVE is `pt-PT` and `es-ES` | Correct. `pt-br/fleurs` is built as its own slice. | Read from the sources |
| A public set of real Japanese assistant-request speech | "Check whether one already exists" | None found. MInDS-14 has no Japanese; no Japanese extension of Speech-MASSIVE or SLURP turned up; the Japanese sets that exist are synthetic, commercial, or not assistant requests. Not finding one is not proof there is none. | Per a web search |
| English assistant-request speech | Not expected | SLURP, the corpus MASSIVE was built from, has real English recordings whose IDs are MASSIVE's. Its audio is CC BY-NC 4.0. It was added as the English control on 2026-11-14 (its section above). | Read from the source |
| Speech-MASSIVE es-ES speakers | "Speech-MASSIVE is es-ES" | The text is Spain's Spanish, but most speakers were not born in Spain; the largest group was born in Mexico (the notes below). | Its speaker metadata |
| The rollout the market list follows | Apple's announced languages as of November 2026 | Confirmed by Apple's newsroom post of 26 October 2026. It names no variant for Portuguese or Spanish. | Per a web read |

## Tables

<!-- data-summary:start -->
_Generated by `uv run asr-eval data summary` from `manifests/build_report.json`._

A slice is reported on its own with at least 10 speakers and 200 utterances in its test split (FLEURS: utterances only). Dev and test are capped at 1000 utterances per slice, stratified by speaker (FLEURS: by sentence); slices of assistant requests (Speech-MASSIVE, SLURP) are not capped, because the request is the unit there. Utterances under 0.3 s or over 30.0 s are excluded. Comparability slices keep their published split whole: no cap and no duration exclusion. A reported slice with fewer than 30 speakers (FLEURS: sentences) in a split is marked `low-n` there: it can show a direction, never a headline claim. ASCEND's intervals resample conversations, two speakers each, so its slices rest on half as many clusters as the Speakers column shows. Seed 1234; audio decoded with ffmpeg 6.1.1-3ubuntu5.

### Sources: licenses and citations

From `configs/slices.yaml`. Credit these when you use the data or anything derived from it.

| Source | License | Citation |
|---|---|---|
| ascend | CC BY-SA 4.0 | Lovenia, Cahyawijaya, Winata et al. ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation. LREC 2022. |
| common_voice | CC0 1.0, plus the Mozilla Data Collective terms (no re-hosting or re-sharing; no attempt to identify speakers) | Ardila, Branson, Davis, Henretty, Kohler, Meyer, Morais, Saunders, Tyers and Weber. Common Voice: A Massively-Multilingual Speech Corpus. LREC 2020. |
| fleurs | CC BY 4.0 | Conneau, Ma, Khanuja, Zhang, Axelrod, Dalmia, Riesa, Rivera and Bapna. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. arXiv:2205.12446, 2022. |
| massive_agents | CC BY 4.0 | Kulkarni, Mazzia, Gaspers, Hench and FitzGerald. MASSIVE-Agents: A Benchmark for Multilingual Function-Calling in 52 Languages. Findings of EMNLP 2025, pp. 20193-20215. |
| openslr | CC BY-SA 4.0 (© 2018, 2019 Google) | Guevara-Rukoz, Demirsahin, He, Chu, Sarin, Pipatsrisawat, Gutkin, Butryna and Kjartansson. Crowdsourcing Latin American Spanish for Low-Resource Text-to-Speech. LREC 2020, pp. 6504-6513. |
| slurp | audio CC BY-NC 4.0 (non-commercial; evaluation only here); text CC BY 4.0 | Bastianelli, Vanzo, Swietojanski and Rieser. SLURP: A Spoken Language Understanding Resource Package. EMNLP 2020, pp. 7252-7262. |
| speech_massive | CC BY-NC-SA 4.0 (non-commercial; evaluation only here) | Lee, Calapodescu, Gaido, Negri and Besacier. Speech-MASSIVE: A Multilingual Speech Dataset for SLU and Beyond. Interspeech 2024. |

### Test

| Slice | Status | Utterances | Speakers | Hours | Mean s | Excluded | Capped from | Meets min. |
|---|---|--:|---|--:|--:|---|--:|---|
| `en/fleurs` | reported | 647 | unknown (350 sentences) | 1.77 | 9.9 | – | – | yes |
| `es-419/fleurs` | reported | 907 | unknown (348 sentences) | 3.08 | 12.2 | too long 1 | – | yes |
| `ja/fleurs` | reported | 650 | unknown (321 sentences) | 2.36 | 13.1 | – | – | yes |
| `zh/fleurs` | reported | 944 | unknown (349 sentences) | 3.07 | 11.7 | too long 1 | – | yes |
| `ko/fleurs` | reported | 382 | unknown (270 sentences) | 1.33 | 12.6 | – | – | yes |
| `fr/fleurs` | reported | 675 | unknown (332 sentences) | 1.94 | 10.4 | too long 1 | – | yes |
| `pt-br/fleurs` | reported | 914 | unknown (348 sentences) | 3.19 | 12.6 | too long 5 | – | yes |
| `es/slr/ar` | reported, `low-n` | 1000 | 10 | 1.47 | 5.3 | – | 1399 | yes |
| `es/slr/cl` | reported, `low-n` | 1000 | 10 | 1.66 | 6.0 | – | 1399 | yes |
| `es/slr/co` | reported, `low-n` | 1000 | 10 | 1.63 | 5.9 | – | 1481 | yes |
| `es/slr/pe` | reported, `low-n` | 1000 | 10 | 1.70 | 6.1 | – | 1363 | yes |
| `es/slr/pr` | insufficient | 0 | – | – | – | – | – | – |
| `es/slr/ve` | reported, `low-n` | 1000 | 10 | 1.41 | 5.1 | – | 1439 | yes |
| `es/cv/mexico` | reported (priority) | 703 | 331 | 1.16 | 6.0 | – | – | yes |
| `es/cv/caribe` | reported | 351 | 151 | 0.59 | 6.1 | – | – | yes |
| `es/cv/andino` | reported | 533 | 239 | 0.90 | 6.1 | – | – | yes |
| `es/cv/rioplatense` | reported | 251 | 117 | 0.40 | 5.7 | – | – | yes |
| `es/cv/chileno` | insufficient | 155 | 61 | 0.25 | 5.8 | – | – | no |
| `es/cv/centroamerica` | reported | 216 | 95 | 0.38 | 6.3 | – | – | yes |
| `es/cv/spain_north` | reported | 540 | 251 | 0.85 | 5.7 | – | – | yes |
| `es/cv/spain_south` | reported | 245 | 115 | 0.36 | 5.2 | – | – | yes |
| `ja/cv` | reported | 1000 | 997 | 1.32 | 4.7 | too short 1 | 9019 | yes |
| `zh/cv` | reported | 1000 | 1000 | 1.65 | 5.9 | – | 10679 | yes |
| `zh-tw/cv` | reported | 1000 | 844 | 1.03 | 3.7 | – | 5137 | yes |
| `zh-en/ascend/zh` | reported, `low-n` | 1000 | 10 | 0.58 | 2.1 | too short 18 | 2102 | yes |
| `zh-en/ascend/en` | reported, `low-n` | 1000 | 10 | 0.61 | 2.2 | too short 4 | 1161 | yes |
| `zh-en/ascend/mixed` | reported, `low-n` | 1000 | 10 | 1.18 | 4.3 | – | 1121 | yes |
| `zh-en/ascend-official` | comparability | 1315 | 2 | 0.92 | 2.5 | – | – | no |
| `es-es/smassive` | reported | 735 | 81 | 0.87 | 4.3 | – | – | yes |
| `fr-fr/smassive` | reported | 762 | 72 | 0.65 | 3.1 | – | – | yes |
| `ko-kr/smassive` | reported | 674 | 31 | 0.55 | 3.0 | – | – | yes |
| `pt-pt/smassive` | reported | 425 | 98 | 0.43 | 3.7 | – | – | yes |
| `es-es/smassive/born-mexico` | reported | 331 | 36 | 0.38 | 4.2 | – | – | yes |
| `es-es/smassive/born-spain` | reported, `low-n` | 202 | 18 | 0.25 | 4.5 | – | – | yes |
| `es-es/smassive/unvalidated` | supplement | 6 | 5 | 0.01 | 3.3 | – | – | no |
| `fr-fr/smassive/unvalidated` | supplement | 26 | 18 | 0.02 | 3.3 | – | – | no |
| `en/slurp/native` | reported | 1356 | 40 | 0.95 | 2.5 | – | – | yes |
| `en/slurp/nonnative` | reported | 1663 | 52 | 1.34 | 2.9 | – | – | yes |

### Dev

| Slice | Status | Utterances | Speakers | Hours | Mean s | Excluded | Capped from | Meets min. |
|---|---|--:|---|--:|--:|---|--:|---|
| `en/fleurs` | reported | 393 | unknown (149 sentences) | 1.04 | 9.5 | too long 1 | – | yes |
| `es-419/fleurs` | reported | 407 | unknown (150 sentences) | 1.34 | 11.9 | too long 1 | – | yes |
| `ja/fleurs` | reported | 266 | unknown (135 sentences) | 0.94 | 12.7 | – | – | yes |
| `zh/fleurs` | reported | 409 | unknown (150 sentences) | 1.27 | 11.2 | – | – | yes |
| `ko/fleurs` | reported | 226 | unknown (129 sentences) | 0.77 | 12.3 | – | – | yes |
| `fr/fleurs` | reported | 289 | unknown (137 sentences) | 0.80 | 9.9 | – | – | yes |
| `pt-br/fleurs` | reported | 385 | unknown (147 sentences) | 1.28 | 12.0 | too long 1 | – | yes |
| `es/slr/ar` | reported, `low-n` | 546 | 4 | 0.68 | 4.5 | – | – | no |
| `es/slr/cl` | reported, `low-n` | 575 | 4 | 0.90 | 5.6 | – | – | no |
| `es/slr/co` | reported, `low-n` | 598 | 4 | 0.87 | 5.2 | – | – | no |
| `es/slr/pe` | reported, `low-n` | 596 | 4 | 1.15 | 7.0 | – | – | no |
| `es/slr/pr` | insufficient | 0 | – | – | – | – | – | – |
| `es/slr/ve` | reported, `low-n` | 597 | 4 | 0.89 | 5.4 | – | – | no |
| `es/cv/mexico` | reported (priority) | 641 | 128 | 1.04 | 5.8 | – | – | yes |
| `es/cv/caribe` | reported | 297 | 58 | 0.51 | 6.2 | – | – | yes |
| `es/cv/andino` | reported | 349 | 70 | 0.60 | 6.2 | – | – | yes |
| `es/cv/rioplatense` | reported | 308 | 62 | 0.52 | 6.1 | – | – | yes |
| `es/cv/chileno` | insufficient | 149 | 30 | 0.23 | 5.6 | – | – | no |
| `es/cv/centroamerica` | reported, `low-n` | 126 | 25 | 0.22 | 6.2 | – | – | no |
| `es/cv/spain_north` | reported | 473 | 94 | 0.74 | 5.6 | – | – | yes |
| `es/cv/spain_south` | reported | 200 | 41 | 0.31 | 5.6 | – | – | yes |
| `ja/cv` | reported | 1000 | 836 | 1.25 | 4.5 | – | 9020 | yes |
| `zh/cv` | reported | 1000 | 686 | 1.49 | 5.4 | – | 10679 | yes |
| `zh-tw/cv` | reported | 1000 | 287 | 0.95 | 3.4 | – | 5137 | yes |
| `zh-en/ascend/zh` | reported, `low-n` | 1000 | 4 | 0.90 | 3.2 | too short 6 | 1085 | no |
| `zh-en/ascend/en` | reported, `low-n` | 342 | 4 | 0.26 | 2.8 | too short 1 | – | no |
| `zh-en/ascend/mixed` | reported, `low-n` | 495 | 4 | 0.72 | 5.2 | – | – | no |
| `zh-en/ascend-official` | comparability | 0 | – | – | – | – | – | – |
| `es-es/smassive` | reported | 170 | 61 | 0.21 | 4.4 | – | – | no |
| `fr-fr/smassive` | reported | 179 | 62 | 0.16 | 3.2 | – | – | no |
| `ko-kr/smassive` | reported, `low-n` | 166 | 28 | 0.15 | 3.2 | – | – | no |
| `pt-pt/smassive` | reported | 111 | 66 | 0.12 | 3.8 | – | – | no |
| `es-es/smassive/born-mexico` | reported, `low-n` | 81 | 29 | 0.10 | 4.4 | – | – | no |
| `es-es/smassive/born-spain` | reported, `low-n` | 33 | 15 | 0.04 | 4.8 | – | – | no |
| `es-es/smassive/unvalidated` | supplement | 2 | 2 | 0.00 | 4.0 | – | – | no |
| `fr-fr/smassive/unvalidated` | supplement | 5 | 3 | 0.00 | 3.0 | – | – | no |
| `en/slurp/native` | reported | 329 | 40 | 0.24 | 2.6 | – | – | yes |
| `en/slurp/nonnative` | reported | 449 | 49 | 0.35 | 2.8 | – | – | yes |

### Training data available

Train splits as built, before training-data preparation removes utterances whose text appears in a test set. Insufficient slices keep their train data for replay.

| Slice | Utterances | Speakers | Hours |
|---|--:|--:|--:|
| `es/slr/ar` | 3704 | 27 | 5.19 |
| `es/slr/cl` | 2400 | 17 | 3.94 |
| `es/slr/co` | 2824 | 19 | 4.31 |
| `es/slr/pe` | 3488 | 24 | 5.73 |
| `es/slr/pr` | 617 | 5 | 1.00 |
| `es/slr/ve` | 1321 | 9 | 1.91 |
| `es/cv/mexico` | 135885 | 582 | 186.84 |
| `es/cv/caribe` | 8526 | 198 | 13.83 |
| `es/cv/andino` | 13980 | 356 | 21.72 |
| `es/cv/rioplatense` | 11230 | 217 | 17.41 |
| `es/cv/chileno` | 4404 | 114 | 6.36 |
| `es/cv/centroamerica` | 6190 | 156 | 9.78 |
| `es/cv/spain_north` | 41666 | 453 | 61.76 |
| `es/cv/spain_south` | 42814 | 194 | 58.10 |
| `ja/cv` | 19696 | 1883 | 25.07 |
| `zh/cv` | 29814 | 678 | 42.88 |
| `zh-tw/cv` | 7433 | 182 | 6.78 |
| `zh-en/ascend/zh` | 2877 | 9 | 2.10 |
| `zh-en/ascend/en` | 1337 | 9 | 1.02 |
| `zh-en/ascend/mixed` | 1709 | 9 | 2.26 |

### Slices not reported on their own

- `es/slr/pr`: insufficient data. no test utterances.
- `es/cv/chileno`: insufficient data. test has 155 utterances and 61 speakers; the reporting minimum is 200 and 10.
- `zh-en/ascend-official`: comparability only, for checks against published numbers: the whole published split, no thresholds, never in the main tables.
- `es-es/smassive/unvalidated`: a supplement: recordings left out of the reported slice, scored only for one extra row with them included. No thresholds.
- `fr-fr/smassive/unvalidated`: a supplement: recordings left out of the reported slice, scored only for one extra row with them included. No thresholds.

### Notes that go with a slice's results

From `configs/slices.yaml`. Each is stated beside the slice's results and in the limitations.

- `ja/cv`: A few of its clips are too short for the sentence in their reference to have been read in full. Nearly all of such a clip's text counts as deleted, for every system, which raises every rate on this slice. The clips are scored as they are.
- `es-es/smassive`: Spain-Spanish wording read mostly by speakers born elsewhere; the largest group was born in Mexico.
- `fr-fr/smassive`: Mostly speakers born in France; it includes a Canada-born group, too small to report on its own.
- `ko-kr/smassive`: Native Korean speakers, nearly all of them living outside Korea.
- `es-es/smassive/born-mexico`: Speakers born in Mexico, by the speaker metadata, reading Spain-Spanish wording. A birthplace, not an accent claim.
- `es-es/smassive/born-spain`: Speakers born in Spain, by the speaker metadata. A birthplace, not an accent claim.
- `en/slurp/native`: Recorded on a headset in one setup, unlike Speech-MASSIVE's crowd recordings on speakers' own devices. Nothing says its speakers are American. A time written with `a.m.` or `p.m.` is charged as an error where the reference writes `am` or `pm`, so part of the distance between systems on this slice is how each writes a time.
- `en/slurp/nonnative`: Speakers whose first language is not English, on the same headset setup. A time written with `a.m.` or `p.m.` is charged as an error where the reference writes `am` or `pm`, so part of the distance between systems on this slice is how each writes a time.

### Lists that are not committed

These lists would say something about each recording's speaker, so they are built locally from the rule in `configs/slices.yaml`. Git holds the rule, the counts (the tables above) and the SHA-256 of each list, which a rebuild must reproduce. The checksum covers a list's header and its recording lines. The license line that a list starts with is not part of it, so its wording can change without changing a checksum.

| Slice | Split | SHA-256 of the list |
|---|---|---|
| `es-es/smassive/born-mexico` | dev | `e18addd60a2ef0f8ec00742a1c8ce06ac16b764a59b7631c965050993f0a2f65` |
| `es-es/smassive/born-mexico` | test | `b87580aa3823ca561e3ad250a0f354143606771fd5d269639bdfc2fe19062fac` |
| `es-es/smassive/born-spain` | dev | `dd0bb08c9bb18832d00c0e388016946510dbd2f5336a2122b604586acb3ed3ac` |
| `es-es/smassive/born-spain` | test | `559a9f3c8550d17aea85b6b8269f96d1c21352fd7bf7639b8e888f8768c15e6c` |

### Tool-call requests by market

From MASSIVE-Agents: 55 functions with 200 function-argument pairs (53 argument names). The markets do not share one request set: across them there are 1957 distinct requests, and only 24 are in every market. So a market is compared with en-US on the requests both have, never by raw success over different request sets.

Dev is one in 5 of the distinct requests (391), spread across functions, the same requests in every market. It is used for tuning and never reported.

| Market | Requests | Dev | Test | Functions used | Test requests also in en-US |
|---|--:|--:|--:|--:|--:|
| en-US | 1952 | 390 | 1562 | 55 | 1562 |
| ja-JP | 1079 | 202 | 877 | 54 | 876 |
| es-ES | 913 | 172 | 741 | 55 | 741 |
| ko-KR | 840 | 166 | 674 | 55 | 671 |
| fr-FR | 972 | 184 | 788 | 55 | 788 |
| pt-PT | 536 | 111 | 425 | 53 | 425 |
| zh-TW | 525 | 100 | 425 | 51 | 425 |

### Speech-MASSIVE: flagged recordings by market

Recordings of tool-call requests. "Audio not validated" recordings are left out of the reported slices and kept in a supplement slice; "transcript reported" recordings stay in.

| Market | Split | Recordings | Audio not validated | Transcript reported | Both | In the reported slice | Of those, transcript not reported |
|---|---|--:|--:|--:|--:|--:|--:|
| es-ES | dev | 172 | 2 | 18 | 0 | 170 | 152 |
| es-ES | test | 741 | 6 | 57 | 2 | 735 | 680 |
| fr-FR | dev | 184 | 5 | 26 | 2 | 179 | 155 |
| fr-FR | test | 788 | 26 | 75 | 0 | 762 | 687 |
| ko-KR | dev | 166 | 0 | 7 | 0 | 166 | 159 |
| ko-KR | test | 674 | 0 | 18 | 0 | 674 | 656 |
| pt-PT | dev | 111 | 0 | 8 | 0 | 111 | 103 |
| pt-PT | test | 425 | 0 | 27 | 0 | 425 | 398 |

### Speech-MASSIVE: speakers by country of birth

Speakers and recordings in the reported slices (dev and test together), from the speaker metadata. A group with fewer than 3 speakers is pooled as "other".

| Market | Country of birth | Speakers | Recordings | Test speakers | Test recordings |
|---|---|--:|--:|--:|--:|
| es-ES | Mexico | 36 | 412 | 36 | 331 |
| es-ES | Spain | 18 | 235 | 18 | 202 |
| es-ES | Chile | 10 | 127 | 10 | 91 |
| es-ES | Unidentified | 13 | 102 | 13 | 91 |
| es-ES | other (3) | 4 | 29 | 4 | 20 |
| fr-FR | France | 49 | 608 | 49 | 487 |
| fr-FR | Canada | 7 | 133 | 7 | 111 |
| fr-FR | Unidentified | 6 | 52 | 6 | 45 |
| fr-FR | other (8) | 10 | 148 | 10 | 119 |
| ko-KR | Korea | 26 | 752 | 26 | 608 |
| ko-KR | Unidentified | 3 | 28 | 3 | 22 |
| ko-KR | other (2) | 2 | 60 | 2 | 44 |
| pt-PT | Portugal | 97 | 529 | 97 | 419 |
| pt-PT | other (1) | 2 | 7 | 1 | 6 |

### Speech-MASSIVE: speakers by first language

Speakers and recordings in the reported slices (dev and test together), from the speaker metadata. A group with fewer than 3 speakers is pooled as "other".

| Market | First language | Speakers | Recordings | Test speakers | Test recordings |
|---|---|--:|--:|--:|--:|
| es-ES | Spanish | 69 | 819 | 69 | 657 |
| es-ES | Unidentified | 12 | 86 | 12 | 78 |
| fr-FR | French | 66 | 889 | 66 | 717 |
| fr-FR | Unidentified | 6 | 52 | 6 | 45 |
| ko-KR | Korean | 28 | 812 | 28 | 652 |
| ko-KR | Unidentified | 3 | 28 | 3 | 22 |
| pt-PT | Portuguese | 97 | 529 | 97 | 419 |
| pt-PT | other (1) | 2 | 7 | 1 | 6 |

### Speech-MASSIVE: speakers by country of residence

Speakers and recordings in the reported slices (dev and test together), from the speaker metadata. A group with fewer than 3 speakers is pooled as "other".

| Market | Country of residence | Speakers | Recordings | Test speakers | Test recordings |
|---|---|--:|--:|--:|--:|
| es-ES | Mexico | 36 | 412 | 36 | 331 |
| es-ES | Spain | 17 | 228 | 17 | 196 |
| es-ES | Chile | 11 | 136 | 11 | 96 |
| es-ES | Unidentified | 13 | 102 | 13 | 91 |
| es-ES | other (3) | 4 | 27 | 4 | 21 |
| fr-FR | France | 37 | 457 | 37 | 358 |
| fr-FR | Canada | 8 | 157 | 8 | 130 |
| fr-FR | United Kingdom | 9 | 93 | 9 | 75 |
| fr-FR | Unidentified | 6 | 52 | 6 | 45 |
| fr-FR | other (8) | 12 | 182 | 12 | 154 |
| ko-KR | Canada | 9 | 361 | 9 | 294 |
| ko-KR | United States | 10 | 264 | 10 | 219 |
| ko-KR | United Kingdom | 4 | 97 | 4 | 71 |
| ko-KR | Korea | 3 | 43 | 3 | 32 |
| ko-KR | Unidentified | 3 | 28 | 3 | 22 |
| ko-KR | other (2) | 2 | 47 | 2 | 36 |
| pt-PT | Portugal | 97 | 529 | 97 | 419 |
| pt-PT | other (1) | 2 | 7 | 1 | 6 |

### Checks and notes by source

**ascend**

- speakers are disjoint across splits (train 9, dev 4, test 10)
- conversations are disjoint across splits (train 6, dev 2, test 5)
- official splits: train 18 speakers, dev 3 speakers, test 2 speakers (train 9869 utterances, dev 1130 utterances, test 1315 utterances); 5 of 13 conversations straddle two official splits
- 13 conversations form 10 disjoint units; speaker_01, speaker_02, speaker_09 took part in two conversations
- our test: 10 speakers, units speaker_03+speaker_04, speaker_05+speaker_06, speaker_07+speaker_08, speaker_13+speaker_14, speaker_17+speaker_18
- our dev: 4 speakers, units speaker_15+speaker_16, speaker_19+speaker_20
- our train: 9 speakers, units speaker_01+speaker_02+speaker_21+speaker_24, speaker_09+speaker_10+speaker_26, speaker_11+speaker_12
- provenance: `{dev_pairs: 2, repo_id: CAiRE/ASCEND, revision: 737e9800ae31be9932ba8464c80366559bd28424, test_pairs: 3}`

**common_voice**

- speakers are disjoint across splits within each cv_locale (es: train 5106, dev 3258, test 6516; ja: train 1883, dev 1142, test 2303; zh-CN: train 678, dev 966, test 2831; zh-TW: train 182, dev 290, test 1269)
- 34 speakers are in one cv_locale's train split and another's dev or test split; they must be dropped from any training data
- es: train 360691 clips, dev 15907 clips, test 15907 clips (official splits)
- es test clips by accent bucket: unlabeled 12850 (5122 speakers), mexico 703 (331 speakers), spain_north 540 (251 speakers), andino 533 (239 speakers), caribe 351 (151 speakers), rioplatense 251 (117 speakers), spain_south 245 (115 speakers), centroamerica 216 (95 speakers), chileno 155 (61 speakers), other 49 (25 speakers), multiple 14 (9 speakers)
- es dev clips by accent bucket: unlabeled 13335 (2744 speakers), mexico 641 (128 speakers), spain_north 473 (94 speakers), andino 349 (70 speakers), rioplatense 308 (62 speakers), caribe 297 (58 speakers), spain_south 200 (41 speakers), chileno 149 (30 speakers), centroamerica 126 (25 speakers), multiple 20 (4 speakers), other 9 (2 speakers)
- es train clips by accent bucket: mexico 135886 (582 speakers), unlabeled 95470 (2817 speakers), spain_south 42814 (194 speakers), spain_north 41666 (453 speakers), andino 13980 (356 speakers), rioplatense 11230 (217 speakers), caribe 8526 (198 speakers), centroamerica 6190 (156 speakers), chileno 4404 (114 speakers), multiple 308 (7 speakers), other 168 (9 speakers), filipinas 49 (3 speakers)
- ja: train 19696 clips, dev 9020 clips, test 9020 clips (official splits)
- zh-CN: train 29814 clips, dev 10679 clips, test 10679 clips (official splits)
- zh-TW: train 7433 clips, dev 5137 clips, test 5137 clips (official splits)
- provenance: `{accent_map: {locales: [es], release: cv-corpus-27.0-2026-09-11}, datasets: {es: {digest: sha256:b7c1f303ebe3c4a637afdd3d31c5aaa3da131a893ce77169db182068f342e4c1, mdc_id: cmu5kitx700pemi073feoiqqu}, ja: {digest: sha256:dba2e11b7b1365360a5f1f31a97cd83410760b9071734c0376d896428c299882, mdc_id: cmu5xbhnf00fmnq07z9p3aa70}, zh-CN: {digest: sha256:e3aeb837ad5148b9081ee3cdda00f8f1021ac30ee261a6527525b721347ed7d8, mdc_id: cmu5lcunh00qimh078sdd5so8}, zh-TW: {digest: sha256:96615945c476f795e03b666d1793b5e7fa8f080bfe92cb73c54fcf6254e2b094, mdc_id: cmu5wkw5i00c6o107jnm3t51u}}, release: cv-corpus-27.0-2026-09-11}`

**fleurs**

- speaker disjointness can't be checked: the source has no speaker IDs (it is evaluation-only)
- 7505 dev and test utterances in 7 languages; no train split is used (evaluation-only)
- provenance: `{repo_id: google/fleurs, revision: 70bb2e84b976b7e960aa89f1c648e09c59f894dd, subsets: [cmn_hans_cn, en_us, es_419, fr_fr, ja_jp, ko_kr, pt_br]}`

**massive_agents**

- input.jsonl and golden.jsonl agree row by row; MASSIVE IDs are unique in each market
- every gold call names one defined function, and every market has the same function definitions
- a request has the same gold function in every market, and is dev in every market or in none
- no test request has the text of a dev request in any market the dev subset was drawn from
- requests and gold tool calls only, no audio
- provenance: `{dev_markets: [en-US, ja-JP, es-ES, ko-KR, fr-FR, pt-PT, zh-TW], dev_one_in: 5, folder: massive-full-converted-all-langs-with-id, markets: [en-US, ja-JP, es-ES, ko-KR, fr-FR, pt-PT, zh-TW], repo_id: AmazonScience/massive-agents, revision: b6156972182bdf34e68c5b5dfbfe6d30db82f104}`

**openslr**

- speakers are disjoint across splits (train 101, dev 20, test 50)
- ar: dropped 90 utterances of 3 excluded speakers (arf_02485, arf_03398, arf_04311): see exclude_speakers in configs/slices.yaml
- ar: 41 speakers (28 female, 13 male): 10 test, 4 dev, 27 train
- cl: 31 speakers (13 female, 18 male): 10 test, 4 dev, 17 train
- co: 33 speakers (16 female, 17 male): 10 test, 4 dev, 19 train
- pe: 38 speakers (18 female, 20 male): 10 test, 4 dev, 24 train
- pr: 5 speakers can't fill 10 test and 4 dev seats plus train, so all go to train
- pr: 5 speakers (5 female, 0 male): 0 test, 0 dev, 5 train
- ve: 23 speakers (11 female, 12 male): 10 test, 4 dev, 9 train
- provenance: `{dev_speakers: 4, exclude_speakers: [arf_02485, arf_03398, arf_04311], resources: {ar: 61, cl: 71, co: 72, pe: 73, pr: 74, ve: 75}, test_speakers: 10}`

**slurp**

- speaker disjointness is not asserted: dev is carved out of the test split by request, so 101 speakers are in both dev and test; the source is evaluation-only and never training data
- only recordings marked 'correct' in test.jsonl and in metadata.json are used; 0 headset recordings of the test split are marked otherwise
- 6281 headset recordings in SLURP's test split; 4237 are recordings of en-US tool-call requests, covering 1815 of 1952 requests; the rest are in no slice
- native speakers: 1685 recordings by 40 speakers (22 female, 18 male)
- nonnative speakers: 2112 recordings by 53 speakers (33 female, 20 male)
- unknown speakers: 440 recordings by 21 speakers (21 unknown) (in no slice: the speaker code doesn't give a first language)
- 234 of the 4237 joined recordings have a reference text that differs from the request's text in MASSIVE (respellings such as 'p. m.' and 'color')
- provenance: `{audio: slurp_real.tar.gz, audio_digest: md5:9efc0f058ced47bf5131c7cb2cade513, market: en-US, repo: pswietojanski/slurp, revision: 8eb16545762be97ace75334109d73824217311f1}`

**speech_massive**

- speaker disjointness is not asserted: dev is carved out of the test split by request, so 216 speakers are in both dev and test; the source is evaluation-only and never training data
- es-ES: 2974 test recordings by 85 speakers; 913 are of a tool-call request, covering 913 of 913 requests, by 81 speakers; the rest are in no slice. 0 of the joined recordings have a text that differs from the request's
- fr-FR: 2974 test recordings by 75 speakers; 972 are of a tool-call request, covering 972 of 972 requests, by 72 speakers; the rest are in no slice. 0 of the joined recordings have a text that differs from the request's
- ko-KR: 2974 test recordings by 31 speakers; 840 are of a tool-call request, covering 840 of 840 requests, by 31 speakers; the rest are in no slice. 0 of the joined recordings have a text that differs from the request's
- pt-PT: 2974 test recordings by 102 speakers; 536 are of a tool-call request, covering 536 of 536 requests, by 99 speakers; the rest are in no slice. 0 of the joined recordings have a text that differs from the request's
- provenance: `{markets: [es-ES, fr-FR, ko-KR, pt-PT], repo_id: FBK-MT/Speech-MASSIVE-test, revision: 2e6d34fb35e3ac7021980fb018e7894b151a5c8e}`
<!-- data-summary:end -->
