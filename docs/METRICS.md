# METRICS

How text is normalized, how errors are counted and how confidence intervals are computed: each choice, its reason and a tiny example. [`DESIGN.md`](DESIGN.md) gives the overall design. The code is `src/asr_eval/normalize/`, `src/asr_eval/metrics/` and `src/asr_eval/compare.py`.

The tiny examples are synthetic inputs. In the sections Normalization, Error rates, Confidence intervals and The release gate, each one is also a test in `tests/`, so it can't drift from the code. The sections Splits, Comparing markets and What counts describe rules; some of their code is still on the roadmap, and their examples are illustrations until then. No number on this page is a result: results are in `docs/REPORT.md`.

## Normalization

### One function, both sides

**Choice.** A reference and a hypothesis go through the same function, `normalize(text, language)`. The language is the slice's `language` in `configs/slices.yaml`. A language without a normalizer of its own gets the base steps.

**Why.** Whatever a rule removes, it removes from both sides, so no system is favoured by how it writes. The rules are meant to remove differences in how something is written. Where a rule can also remove or invent a difference in what was said, that is listed as its cost, below and under each rule. And a market added by config alone is still scored.

**Tiny example.** `¿Dónde duerme el búho?` and `dónde duerme el búho` are the same four words. `donde duerme el buho` has two errors: an accent is part of its word.

### The base steps

**Choice.** In this order:

1. Unicode NFKC. Invisible format characters are removed, and apostrophe look-alikes (`’`, `ʼ`, `´`) become `'`.
2. `[...]` and `<...>` tags are removed with what is inside (`[UNK]` in ASCEND).
3. Parentheses: dropped or kept with their words (below).
4. Lowercase, in every language, so `JR` inside Japanese text equals `jr`. A dotted capital `İ` becomes a plain `i`; Python alone would write `i` plus a combining dot.
5. Digit groups are joined (below).
6. Punctuation and symbols (Unicode categories P and S) become a space.
7. Whitespace is collapsed.

Diacritics stay: NFKC composes them, and combining marks are not touched.

**Why a space and not nothing.** Deleting a mark glues its neighbours together: `l'homme` would become `lhomme`. As a space it gives `l homme`, which a recognizer that writes `l' homme` gives too. Whisper's own basic normalizer does the same.

**What it costs.** Each of these is pinned by a test, so it stays a stated cost.

- A symbol that is spoken is lost. `8%` becomes `8`: a transcript that writes `8 por ciento` has two extra words, and one that drops the percent altogether is not charged for it. English is the exception (below).
- `<...>` is a tag, so the words between a stray `<` and a later `>` go with it. Whisper's normalizers do the same.
- In the languages scored by character (Japanese, Chinese, Korean), a decimal point or a colon between digits disappears: the mark becomes a space and spaces are then removed. `3.5` and `35` are the same string there. In a language scored by words they stay different (`3 5` against `35`). The number step of Japanese and of Chinese keeps the mark (Numbers, below); Korean has no step, so there the two stay the same string.

**Tiny example.** `L’homme, aujourd'hui…` becomes `l homme aujourd hui`.

### Digit groups

**Choice.** A number written in groups of three is joined. It needs a leading group of one to three digits that does not start with 0, then groups of exactly three digits, all with the same separator. The separator can be a space, a no-break space, a thin space, a period or a comma, in every language but English.

**Why.** The same number is grouped differently by language and by system: `19 500` in French and Spanish FLEURS, `19.500` in Portuguese, `19,500` in Korean and Japanese. A recognizer may write any of them where the reference has another.

**Why the leading group is short.** `2019 500` is a year and a count. Its first group has four digits, so it is left alone.

**What it costs.** It can't tell a grouped number from a decimal with three places: `3,141` reads as `3141`. And three three-digit numbers in a row, `100 200 300`, read as one. Where both sides write the number the same way, that is a rare false match. Where they differ, it is a false error: `555 123 456` is joined, and `555-123-456` or `100, 200, 300` is not. On dev the rule fires only on thousands in FLEURS. No step joins a sequence read digit by digit, such as a phone number (Numbers, below).

**Tiny example.** `19 500 personas`, `19.500 personas` and `19,500 personas` all become `19500 personas`. `2019 500` stays `2019 500`.

### Parentheses: a rule frozen by ear

**Choice.** Both variants exist: the words inside parentheses are dropped, or kept. The default is to drop them, which is Whisper's convention. A language gets its own rule from what speakers said:

- A person listens to a dev sample (`asr-eval data listen <slice> --where parentheses`) and marks each clip yes, no or unclear: were the words said?
- The words are kept when they were said in more than half of the clips judged yes or no, with at least 10 judged. Otherwise the language is frozen on drop.
- A language with fewer than 10 judged clips, or with no parentheses at all in its dev references, is also frozen on drop, the default, and the report says so. Every language scored on test has a frozen rule.
- One rule per language at most, the same for every system. It goes into `configs/metrics.yaml`, with the tally that gave it kept beside it.
- `asr-eval data answer <folder>` takes the answers one key at a time (y, n, u; s skips, b goes back, q quits), for this check and for the number pairs. It writes the key that was pressed into that one cell and nothing else, saves after every answer, and never suggests or fills in an answer.
- The other variant is reported as a sensitivity row.

The threshold was fixed on 2026-11-14, before anyone listened.

**Frozen on 2026-12-03,** before any test recording was transcribed. English and Spanish keep the words. Chinese keeps the ones in Chinese characters and drops the Latin-script ones (`keep_cjk`, below). French, Japanese, Korean, Portuguese and mixed Mandarin–English drop them, which is the default: nobody judged the French, Japanese, Korean or Portuguese clips, and the mixed dev references have no parentheses. The report's table of rules shows the answers behind each rule.

**Why not pick the variant that scores better.** A rule chosen because it lowers an error rate is tuned on the number it reports. What speakers said can be heard without any system's output.

**Why it matters.** References hold such words often: an acronym after a name, a Latin-script name after its Chinese form, a reading gloss in Japanese. If the speaker read them and they are dropped, a system that writes them without parentheses is charged insertions. If the speaker skipped them and they are kept, every system is charged deletions.

**Tiny example.** `de Lima (ADL) Inc` becomes `de lima inc` (drop) or `de lima adl inc` (keep). `a (b c` has no closing mark, so only the mark goes: `a b c`.

**Chinese: judged by what the parentheses hold.** This was fixed before anyone listened to a Chinese clip. A Chinese reference can have two kinds of parentheses: a phrase in Chinese characters, which speakers mostly read aloud, and a gloss in Latin script, which they mostly skip. Some references have both, and then neither "drop" nor "keep" says what was read. It was found on dev, in the clips behind an error rate twice a published one. So for Chinese:

- There are two more rules. `keep_cjk` keeps the parentheses that hold a Chinese character and drops the others; `keep_latin` is the reverse. A part counts as Chinese when it has a Chinese character anywhere in it, so a Chinese phrase with a foreign name inside it is Chinese; a part with none is a Latin-script gloss, an abbreviation or a number.
- The listening export has two answer columns, `said_cjk` and `said_latin`, each left blank where a clip has no parentheses of that kind. The same threshold applies to each column on its own: more than half of the clips judged, with at least 10 judged, or that kind is dropped. Both kept is `keep`, both dropped is `drop`.
- The export holds every Chinese dev clip with parentheses, not a sample: 22 of the 65 have a part in Chinese characters, and a sample of 30 held 9 of them, under the minimum.
- Three variants are always scored for Chinese: the rule's own in the headline, and the others among `drop`, `keep` and `keep_cjk` as sensitivity rows.
- The choice still comes only from what a person hears. The other languages keep one column and two variants.

**Tiny example.** `小猫（Kitty）在睡觉（睡得很香）` ("the kitten (Kitty) is asleep (sound asleep)") becomes `小猫在睡觉` under drop, `小猫kitty在睡觉睡得很香` under keep, and `小猫在睡觉睡得很香` under `keep_cjk`. A recognizer that writes what the speaker read, the phrase and not the gloss, is charged four insertions under drop, five deletions under keep, and nothing under `keep_cjk`.

### English: Whisper's normalizer

**Choice.** English goes through OpenAI Whisper's `EnglishTextNormalizer`, copied unchanged at a pinned commit (`src/asr_eval/normalize/_whisper/`, MIT). It lowercases, expands contractions, drops fillers (`uh`, `um`, `hmm`), writes spelled-out numbers as digits, maps British spellings to American ones, and removes punctuation and diacritics.

**Why.** It is what the Whisper paper scored English with, so English numbers here can be compared with published ones.

**What is ours around it.**
- Before: NFKC; apostrophe look-alikes become `'`, because its contraction rules know only the straight one; tags are removed. For the "keep" variant the two parenthesis marks are removed first, since Whisper drops the words.
- After: a token made only of periods is removed. Whisper alone turns `wait...` into `wait .`.

**Quirks to know.**
- Every `'s` becomes `is`: `Smith's dog` is `smith is dog`.
- `o` is a spoken zero, so `five o'clock` reads as `50 clock`.
- A reference that is only a filler normalizes to nothing. ASCEND's English slice has such utterances; whatever a system writes for them counts as insertions.

**Tiny example.** `I'm sure it's twenty-one dollars.` becomes `i am sure it is $21`.

### Numbers: digits against words

**Choice.** Four parts.

- **A number step per language,** wherever one can be written as a rule: English (Whisper's own), Spanish, French, Portuguese, Japanese and Chinese. It writes a number as digits on both sides. Korean and mixed Mandarin–English have none.
- **One rule per language** in `configs/metrics.yaml`. `normalized` puts the step into the headline row and `as_written` leaves it out. The other variant always stands beside it as a sensitivity row: `wer_no_number_step` beside a headline with the step, `wer_number_step` beside one without. Japanese gets that row at the reading level too. Until a rule is frozen, English is scored with its step and every other language without.
- **A counter** (`digit_mismatches`), for every language and every row: the error regions where one side is only digits and the other has no digit.
- **A comparison across languages uses each language's as-written row,** always. Korean can only be as written, so any other choice would compare a language that had its formatting differences removed with one that had not. Every row of a score file says which it is (`numbers`).

**Why.** The assistant references spell numbers out (`trae cinco sillas`), and recognizers often write digits (`trae 5 sillas`). Left alone, a system that writes `5` is charged against one that writes `cinco`, so two systems would be ranked by their formatting. Japanese is included: 七時 against 7時 (shichi-ji, "seven o'clock") is wrong on the surface and still wrong at the reading level, because a digit has no reading.

**A rule is frozen by reading, not by its effect.** Number handling is decided on dev and frozen before any test run, under the same guard as parentheses: from what a person read, never from which variant gives the lower error rate. A language is `normalized` when at least 10 dev pairs were judged and at most 1 in 20 of those judged was a "no" (the two sides are not the same number). Otherwise it is `as_written`. The threshold was fixed on 2026-11-16, before anyone read a pair. `normalized` is refused for a language with no step: its rows would be computed as written under the name of a step.

**Frozen on 2026-12-03,** before any test recording was transcribed. English, Spanish, French and Portuguese are `normalized`. Japanese and Chinese are `as_written`: their pairs were left unread, so fewer than 10 were judged. Korean and mixed Mandarin–English are `as_written` for want of a step. The report's table of rules shows the answers behind each rule.

**What is read.** A step is right when the things it makes equal are the same number. `asr-eval data numbers-review` lists exactly those, from every full dev run: each place where a reference and a recognizer wrote a number differently and the step writes it the same way for both, so that no error is counted there. Per language it exports a seeded sample of 40 distinct pairs to `data/review/numbers/<language>/`, each with how often it occurred. The sample is over distinct pairs, so `cinco` against `5` does not crowd out the rare ones. A pair is listed only when the whole piece that the step rewrote matches: Whisper's step writes `200m` as `200 m`, and a match on the `200` alone, with the `m` still an error, is not one. A person writes yes, no or unclear in the `same` column, and `asr-eval data numbers-tally` shows the rule each tally gives. Japanese pairs carry a romaji reading of both sides, machine-made. The files hold dataset text and stay under `data/`.

**What the step does in Spanish, French and Portuguese.** Cardinal number words become digits: `veinticinco` is `25`, `dos mil diecinueve` is `2019`, `quatre-vingt-dix-sept` is `97`, `cento e vinte e três` is `123`. Digits before a scale word are multiplied by it (`5 mil` is `5000`). It runs on text that is already normalized, with its punctuation gone, so a comma that a recognizer adds can't change what a number is.

**What it does in Japanese and Chinese.** Runs of numeral characters become digits: 二千二十四 (nisen nijūyon) is `2024`, 三百六十五 is `365`, and a run with no unit is read digit by digit (二〇二四 is `2024` too). A period or a colon between two digits is kept, so `3.5` and `35` are different strings, and 点 between two numbers is a decimal point. In Chinese, 两 counts as two, and the short form of speech is read as it is meant: 一百五 is `150`.

**What every step leaves as written.**

- A lone `un`, `una`, `une`, `um` or `uma`. It is usually an article, and writing it as `1` would hide a gender error (`un casa` for `una casa`). Spanish `uno` is converted. So `una` against `1` stays an error.
- A time said in words (`siete y media` against `7:30`), an ordinal, a fraction, a decimal comma said aloud (`tres coma cinco`), a Roman numeral.
- A sequence read digit by digit in a language written with spaces: `cinco cinco cinco` is `5 5 5`, not `555`.
- A number spelled in kana or hangul, and a loanword for one.
- A decimal times a unit: 三点五万 and `3.5万` both become `3.5万`, and neither becomes `35000`.
- Chinese 两 beside another numeral with no unit: 两三 is "two or three", and a recognizer's `23` for it is an error.

**What it costs.**

- A word that only looks like a number is rewritten too: 千 in 千葉 (Chiba), `neuf` meaning "new", 一 in 一起. Both sides get the same treatment, so no match is lost, but such a reference grows by a few characters and an error in it weighs a little more.
- Where one number ends and the next begins is a guess when nothing stands between them. A word joins the number being read while it has a free place there. `dos mil tres mil` is read as 2000 and 3000, because the second `mil` needs something to multiply.
- After the step, what the counter still finds is mostly not formatting: a homophone of a number (午 for 五), a number the step does not cover, or a wrong number.

**What the counter does not do.** It does not check that the two sides name the same number: `15` against `cincuenta` counts. It misses a number whose error region holds another error, and a number with a unit in the same token (`100m`).

**For tool calls (planned).** Argument matching must treat a number written as digits and as words as equal, tested on dev. Otherwise speech cost is inflated by formatting.

**Tiny example.** `trae cinco sillas azules` against `trae 5 sillas azules`: as written, one region and one error; with the step, none. `en 2019` against `en dos mil diecinueve`: one region and three errors as written; none with the step. `son 20` against `son 21`: an error either way, and not one the counter sees, because that is a wrong number.

### Spanish

**Choice.** The base steps, which remove `¿` and `¡` with the other punctuation and keep diacritics, and the number step where the rule says so (Numbers, above). Two additions:

- OpenSLR's Venezuelan prompts carry text-to-speech markup: `a_letter` marks a one-letter word and `He_es` a Spanish word that looks English. The speaker says the word, so the markup is unwrapped.
- A diagnostic, `wer_no_diacritics`, removes accents and the diaeresis. `ñ` stays: it is a letter of its own, and `año` and `ano` are different words.

**Why the diagnostic.** It shows how much of a Spanish error rate is a missing accent on an otherwise right word.

**Tiny example.** `¿Quiere que llame a_letter todos` becomes `quiere que llame a todos`. With the diagnostic, `El niño está aquí` becomes `el niño esta aqui`.

### French and Portuguese

**Choice.** The base steps, and the number step where the rule says so (Numbers, above).

**Tiny example.** `Est-ce que c'est vrai ?` becomes `est ce que c est vrai`. `Disse-me que não.` becomes `disse me que não`.

### Japanese: the surface form

**Choice.** The base steps, then every space removed. CER counts characters. NFKC folds full-width letters and digits to ASCII and half-width katakana to full-width. The long-vowel mark `ー` and the repeat mark `々` are letters and stay. Where the rule says so, the number step turns numeral characters into digits (Numbers, above).

**Tiny example.** `「私は、ＪＲに乗る。」` (watashi wa JR ni noru, "I take the JR") becomes `私はjrに乗る`.

### Japanese: reading-level CER

**Choice.** Beside surface CER, every Japanese table reports reading-level CER. Both sides are turned into katakana by the dictionary (fugashi with unidic-lite), using each word's pronunciation, and CER is counted on that. The reading is computed from the normalized surface, so two sides with the same surface always have the same reading. A word with no reading keeps its text.

**Why.** Japanese has several correct spellings of one word: kanji, kana or a mix. Surface CER charges a transcript for choosing another spelling. The reading level removes that.

**What it adds.** Reading noise. The dictionary picks one reading per word, is sometimes wrong for names and numbers, and prefers some formal readings. It also forgives a real error: a wrong word that has the same reading as the right one, a homophone, counts as correct at the reading level. So the two numbers bracket the truth: surface CER counts spelling choices as errors, and reading-level CER forgives them, forgives homophone errors with them, and adds a little noise of its own.

**Ten examples.** The readings are machine-made; the romaji is beside each.

| Reference | Hypothesis | Reading of the reference | Reading of the hypothesis | Same reading? |
|---|---|---|---|---|
| 子供 | こども | コドモ (kodomo) | コドモ (kodomo) | yes: "child", in kanji and in kana |
| 東京 | とうきょう | トーキョー (tōkyō) | トーキョー (tōkyō) | yes |
| 行なう | 行う | オコナウ (okonau) | オコナウ (okonau) | yes: two spellings of the ending |
| 頑張ります | がんばります | ガンバリマス (ganbarimasu) | ガンバリマス (ganbarimasu) | yes |
| 明日 | あした | アス (asu) | アシタ (ashita) | **no**: the dictionary's reading is formal, and people mostly say ashita |
| 私 | わたし | ワタクシ (watakushi) | ワタシ (watashi) | **no**: a formal reading again |
| 日本 | にほん | ニッポン (nippon) | ニホン (nihon) | **no**: both readings are in use |
| 十時 | 10時 | ジュージ (jūji) | 10ジ (10 ji) | **no**: a digit has no reading |
| 一日 | 1日 | イチニチ (ichinichi) | 1カ (1 ka) | **no**: and the digit changes how 日 is read |
| コンピューター | コンピュータ | コンピューター (konpyūtā) | コンピュータ (konpyūta) | **no**: a loanword with and without its last long vowel |

The first four are what the metric is for. The other six are its known limits: a transcript that is right and still does not match. `tests/test_normalize_cjk.py` pins all ten.

### Chinese: Traditional folded into Simplified

**Choice.** For `zh` slices, mainland and Taiwan, OpenCC folds Traditional characters into Simplified on both sides before counting. Punctuation and spaces are removed. The OpenCC config is `t2s`, which maps characters only. A sensitivity row, `cer_no_script_fold`, skips the fold. Examples in the report keep the market's own script. Where the rule says so, the number step turns numeral characters into digits, after the fold (Numbers, above).

**Why.** Whisper sometimes answers Traditional speech in Simplified characters, and the other way round. The words are right, so the script is not counted.

**Why `t2s`.** The `tw2s` and `tw2sp` configs also swap Taiwan's words for the mainland's, which would change what was said.

**What it costs.** The fold is many-to-one in places: `髮` and `發` both become `发`. A few real differences between two Traditional characters are forgiven.

**Tiny example.** `這個軟體` and `这个软体` are the same four characters after the fold. `軟體` becomes `软体`, not `软件`.

### Korean

**Choice.** The base steps, then every space removed. CER counts syllable blocks.

**Why.** Korean spacing varies between writers, so a space is not evidence of an error.

**Tiny example.** `할 수 있다` and `할수있다` are the same four characters.

### Mixed Mandarin–English

**Choice.** For `zh-en` slices the text keeps its spaces, and the mixed tokenizer counts each Chinese character and each Latin-script word as one token. Chinese gets the same script fold as `zh`. An apostrophe inside a Latin word is dropped, so `don't` stays one token. The English parts do not go through Whisper's English normalizer.

**Why not Whisper's normalizer for the English parts.** It rewrites `don't` as `do not` and number words as digits. That would change the token count on one side of a switch.

**Tiny example.** `我今天去 shopping mall` is six tokens: four characters and two words. `I don't know 這個` becomes `i dont know 这个`.

### Turkish and Vietnamese (for markets not yet added)

**Choice.**
- Turkish lowercases `İ` to `i` and `I` to `ı` before anything else. Python's `str.lower()` gives `i` for `I`, and `i` plus a combining dot for `İ`: both wrong for Turkish.
- Vietnamese uses the base steps. NFKC brings a vowel with two marks to one form, however it was typed.

**Known limits.**
- Vietnamese tone-mark placement has an old and a new convention: `hoà` and `hòa`. They are different letters, not different encodings, so no Unicode form makes them equal. A transcript in the other convention is scored as wrong.
- Turkish lowercasing turns every capital `I` into a dotless `ı`. That is right for `IĞDIR` and wrong for a foreign name: `Instagram` becomes `ınstagram` and no longer matches a reference that writes `instagram`. Nothing in the text says which words are foreign. How often it happens has to be measured on dev before tr-TR is scored.

**Tiny example.** `KIZ` ("girl") becomes `kız`, not `kiz`. `Việt` typed as one character, or as `e` plus two marks in either order, is the same word.

### Versions

**Choice.** `NORM_VERSION` is recorded in every score file, with the label of the options used (`default`, `parentheses=keep`, ...). It is bumped whenever a normalized string could change. Three packages decide part of the output and are pinned in code (`NORM_PINS`): OpenCC, fugashi and unidic-lite. A test compares the pins with what is installed, and another re-hashes the copied Whisper files. Version 2 (2026-11-16) added the number steps of Spanish, French, Portuguese, Japanese and Chinese; no row that existed under version 1 changed with it. Version 3 (the same day, before any rule was frozen) leaves Chinese 两 beside another numeral as written: 两三 is "two or three", not 23. Version 4 (2026-11-17, before any rule was frozen) added the two parentheses rules that go by what the parentheses hold; no row that existed changed.

**Why.** Hypotheses are transcribed once and scored many times. A score is only comparable with another if both say which normalizer made them.

## Error rates

### What a token is

**Choice.**
- **WER:** words, split on spaces after normalization.
- **CER:** characters, one Unicode code point each, spaces left out. After NFKC a kana with its voicing mark, a Korean syllable block and an accented letter are one code point each.
- **MER** (mixed error rate, for code-switching): each CJK character is a token, and so is each other run between spaces.

`jiwer.mer` is the *match* error rate, a different metric. It is not used. jiwer is a test oracle only: on random inputs our total error count must equal its.

### One aligner, and how ties are broken

**Choice.** One Levenshtein alignment serves WER, CER and MER. A substitution, a deletion and an insertion each cost 1, so the number of errors is always the minimum edit distance. Where several alignments reach that minimum, the choice is fixed in two steps:

1. Take an alignment with the most matches.
2. Where alignments still tie, walk back from the end of both sequences: take a match or a substitution if it is optimal, otherwise a deletion, otherwise an insertion.

**Why one aligner.** The three metrics then differ only in what a token is. And the same alignment feeds the number counter, the code-switching breakdown and, later, the judge.

**Why the most matches.** A word that was recognized is then reported as recognized. A dropped word and an added word nearby show up as a deletion and an insertion, not as two substitutions, which is what the insertion rate and the number counter need to see.

**What this is not.** It is a tie-break inside the minimum edit distance. It is not NIST sclite's weighted alignment (substitution 4, deletion 3, insertion 3), which can give a different error total. Here the total never depends on the rule, and it equals jiwer's on every input. Only the split into substitutions, deletions and insertions can differ.

**Tiny example.** `the cat sat on mat` against `the cat on the mat` is two errors either way. The rule reports `sat` dropped and `the` added, with `on` matched; two substitutions would leave `on` unmatched. `a b` against `b a` is one match, one deletion and one insertion.

### Corpus-level, never a mean of utterances

**Choice.** A rate is total errors over total reference tokens.

**Why.** A mean of per-utterance rates lets a one-word utterance weigh as much as a long one.

**Tiny example.** One wrong one-word utterance and one perfect nine-word utterance: 1 error in 10 words is 0.1. The mean of the two utterance rates would be 0.5.

### What a result stores

**Choice.** Beside the rate: the substitution, deletion and insertion counts; the share of utterances with at least one error; the insertion rate; and the ratio of hypothesis tokens to reference tokens, where a value well above 1 points to hallucination.

**Edge cases.**
- An empty hypothesis is all deletions.
- A reference that normalizes to nothing adds its hypothesis tokens as insertions and no reference tokens. What a recognizer writes over noise still counts.
- A rate can exceed 1.
- With no reference tokens at all there is no rate.

### The code-switching breakdown

**Choice.** For mixed utterances, three views of the same errors:

- **By script.** A substitution or a deletion belongs to the script of the reference token, and an insertion to the script of the inserted token. The parts add up to the total.
- **At switch points.** A switch point is where a CJK token and a Latin-script token stand side by side in the reference. Errors at switch points are the substitutions and deletions on those two tokens, plus the insertions that fall into the gap between them.
- **Cross-script substitutions.** A Latin-script word replaced by a CJK character, or the other way round: the right thing in the wrong language, or a translation.

A digit run is neither script, so it is not a switch.

**Tiny example.** `我 去 | shopping mall` against `我去购物中心`. The alignment inserts `购` and `物`, then substitutes `shopping` and `mall`. By script: two CJK errors, two Latin errors. Both substitutions cross scripts. At the switch point: the two insertions and `shopping`, three errors; `mall` is the one error away from it.

### Duration buckets

**Choice.** Short-utterance slices are also reported by duration, in buckets with edges at 1, 2, 4 and 8 seconds (`configs/metrics.yaml`). An edge belongs to the bucket above it.

**Why.** ASCEND's utterances are a couple of seconds long. A recognizer with little context behaves differently there, and one pooled rate hides it. The edges come from ASCEND's dev durations.

**Tiny example.** A clip of exactly 2 s is in `2-4`.

### Versions

`METRIC_VERSION` is recorded in every score file. It is bumped when a tokenizer, the tie rule, what a rate counts or how the bootstrap draws changes.

## Confidence intervals

### The cluster bootstrap

**Choice.** Every rate has a 95% interval from a bootstrap that resamples clusters, 10,000 times. A drawn cluster brings all of its utterances. The interval is the percentile interval of the resampled rates, and the point estimate comes from the data itself.

**What a cluster is.** The speaker. Three sources differ, each for a reason given below: FLEURS resamples sentences, ASCEND conversations, and synthetic speech requests.

**Why clusters.** One speaker's clips share a voice, a microphone and an accent, so their errors go together. Resampling single utterances would treat them as independent and give an interval that is too narrow.

**Why 10,000.** Gate verdicts depend on the interval's endpoints, and 1,000 resamples leave visible noise there. Each cluster is reduced to two sums first, so a resample is a draw of indices and two additions, and 10,000 stay fast.

**Reproducible.** The draws come from numpy's raw PCG64 stream, which numpy guarantees not to change between versions. The seed is a hash of the project seed and the slice's name, so a slice's interval does not depend on which other slices are scored. Clusters are sorted first, so input order does not matter.

**Tiny example.** Two clusters, one with every token wrong and one with none. A resample draws both, or the first twice, or the second twice: rates 0.5, 1 and 0. A quarter of the resamples are 0 and a quarter are 1, so the 95% interval is 0 to 1.

### Paired comparisons

**Choice.** Two runs on the same utterances are compared with a paired bootstrap: each resample draws the clusters once and uses them for both runs. It gives the absolute change, the relative change, and an interval for each.

**Why.** What the two runs share, a hard speaker or a noisy clip, cancels in the difference. Two separate intervals would count it twice.

**Tiny example.** A candidate with half the baseline's errors in every cluster has a relative change of exactly −0.5 in every resample, whatever it draws.

### The comparison file

**Choice.** `asr-eval compare BASELINE CANDIDATE` scores both runs from their stored hypotheses and writes one file, `results/comparisons/<baseline>--<candidate>.json`. For every slice the two runs share and every metric row, it holds both rates, the candidate's less the baseline's, that difference relative to the baseline, and the paired interval of each. For an error rate a positive change means the candidate is worse. `--gate` adds the release gate's outcome per reported slice, and `--target` names the slices of the market a fix is for, which adds SHIP or HOLD.

**Why a file.** Hypotheses are never committed, so a paired comparison can't be made again from a clone. Its result has to be committed for the report to read it.

**What ties it to its runs.** The file names both runs with their fingerprints and a digest of their hypotheses. A test checks that each is a committed run whose score file was made from the same hypotheses under the same normalizer and metric versions. `asr-eval compare ... --check` writes nothing and fails unless the stored file is what comparing the two runs gives now.

**What it holds and never holds.** Totals per slice: no utterance ID, no speaker ID, no text, no duration. A withheld slice gets what every slice gets, under the same check as in a score file: its totals have to leave the subset hidden. A supplement slice is never compared, and a comparability slice is compared and never gated.

**What is refused.** Two runs of different splits, two runs limited differently, runs that share no slice, a slice whose list differs between them, a run that is not complete or whose hypotheses are not on this machine, and a test split whose rules are not frozen.

**A relative change needs a baseline with errors.** In a resample where the baseline has none, no relative change can be stated, and that resample is left out of the interval. On a slice with very few errors the interval then rests on the resamples that hold one.

**Tiny example.** Three sentences. The baseline has errors in two of them, 6 in 22 words, and the candidate has 1. The difference is −5/22. A resample that draws the error-free sentence three times shows no difference, and that happens once in 27 draws, more often than the 2.5% beyond the interval's upper end. So the interval ends at 0 and does not exclude it.

### FLEURS: resample sentences, not speakers

**Choice.** For the FLEURS slices (`en/fleurs`, `es-419/fleurs`, `ja/fleurs`, `zh/fleurs`, `ko/fleurs`, `fr/fleurs`, `pt-br/fleurs`), the bootstrap resamples sentence IDs instead of speakers. A drawn sentence brings all of its recordings into the resample. The paired bootstrap for deltas works the same way. Most other sources resample speakers; ASCEND and synthetic speech have rules of their own, below.

**Why.** FLEURS publishes no speaker IDs. Its TSVs hold a sentence ID, a file name, the raw and normalized transcriptions, the normalized text spelled out character by character, the sample count and gender (checked on the four test splits on 2026-11-09). The `id` column is the sentence ID: each ID has one transcription, and the same IDs recur across languages. A sentence can have several recordings, sometimes by speakers of different genders. Recordings of one sentence share its words, names and numbers, so their errors tend to go together. Keeping them in one cluster puts that into the CI; resampling single recordings would ignore it.

**Caveat: these CIs are probably a bit too narrow.** They can't account for the same speaker reading several sentences. One speaker's recordings land in different clusters, and the bootstrap treats them as independent even though they share a voice, an accent and a recording setup. So:
- A FLEURS CI that only just excludes 0, for example in the regression gate, is weaker evidence than it looks.
- Don't compare FLEURS CI widths with those of speaker-clustered slices.
- Paired deltas share the problem in part. Speaker effects common to both runs cancel in the difference; speaker-specific gains or losses don't.

**Reporting.** FLEURS n lists utterances, sentences and hours, with speakers unknown. Its slices can't be checked against the 10-speaker reporting minimum, so they need only the 200 utterances.

**Tiny example.** Sentence A has three recordings and sentence B has one. A resample that draws A twice and B not at all scores A's three recordings twice and B's recording not at all.

### ASCEND: resample conversations

**Choice.** For the ASCEND slices the bootstrap resamples conversations, not speakers. The test split has 10 speakers in 5 two-person conversations.

**Why.** The two sides of a conversation share a session, a topic and each other's wording. A speaker is not independent of the person they are talking to, so the conversation is the unit.

**Caveat.** Five clusters give a very rough interval. The slices are `low-n` either way: they can show a direction, never a claim.

**Tiny example.** Speakers P and Q talk to each other. A resample that draws their conversation takes every utterance of both; it never takes P without Q.

### Synthetic speech: resample requests

**Choice.** For synthetic slices the bootstrap resamples requests and keeps each request's recordings together. Three rules come with it:

- Every synthetic interval is labeled "request sampling only, voices held fixed".
- Per-voice results stand beside each synthetic number.
- A gate verdict from a synthetic slice carries a `synthetic` tag in the gate table and the brief, shown with the trust band (`docs/DESIGN.md`, the roadmap).

**Why not voices.** A market has about four voices. Four clusters would make every synthetic slice `low-n`, so Japanese, Taiwan Mandarin and Mexican Spanish could never lead a table or get a verdict.

**What the interval leaves out.** How much a result would move with other voices. The label says so, the per-voice results show the spread there is, and the trust band carries the difference between synthetic and real speech.

**Tiny example.** Request 412 is spoken by four voices. A resample that draws request 412 takes all four recordings.

### `low-n`

**Choice.** An interval that rests on fewer than 30 clusters is marked `low-n` (`rules.low_n_clusters` in `configs/slices.yaml`). It keeps its interval, labeled approximate.

**Why.** A bootstrap over few clusters gives an interval that is too narrow. Such a slice can show a direction, but it never gets a PASS or a FAIL in the gate and never carries a headline claim.

**Tiny example.** A slice with 29 speakers is `low-n`; with 30 it is not.

## Splits

### Speech-MASSIVE and SLURP: dev and test share speakers

**Choice.** For the assistant-request slices from Speech-MASSIVE (`es-es/smassive` and the others) and SLURP (`en/slurp/native`, `en/slurp/nonnative`), dev and test both come from the source's test split. A recording is in dev when its request is in the dev subset of the requests, and in test otherwise. The build does not assert that dev and test are speaker-disjoint for these two sources. It logs how many speakers are in both, and `data check` logs the skip.

**Why.** The requests have no dev split of their own, so dev is a seeded fifth of the request IDs, the same IDs in every market (`docs/DESIGN.md`). A speaker in these sources records many requests, so a split by request cannot also be a split by speaker. Splitting by speaker would give each market different dev requests, and a prompt tuned on a request in one language would then be reported on its translation in another. The request-level leak is the one that matters here, because what is tuned on dev is prompts, argument rules and decoding choices, not a model's fit to voices.

**What keeps it safe.** Both sources are evaluation-only: nothing trains on them, so no model can learn a test speaker's voice from dev. The code enforces that. A source marked evaluation-only may not have a single train record, and only an evaluation-only source may share speakers between dev and test; either breach stops the build.

**Caveat.** A decoding choice made on dev is made on the same voices it is later reported on. With one setting shared by every model and market, this is a small effect, but it is not zero.

**Tiny example.** Speaker P records requests 3, 8 and 12. Request 8 is in the dev subset. P's recording of request 8 is in dev, and P's recordings of 3 and 12 are in test.

### Requests with the same text stay together

**Choice.** The dev subset is drawn by MASSIVE ID, a seeded fifth spread across functions. IDs whose requests have the same text in any of the seven markets are drawn as one unit: all dev or all test. Text is compared after folding Unicode form, case, punctuation and spacing.

**Why.** MASSIVE holds some sentences more than once, under different IDs. Drawn by ID alone, a sentence could be tuned on in dev and reported in test. An ID-only draw had put a handful of such requests into test in every market but one.

**What it costs.** A unit of several IDs that would take a function over its share is passed over, so a function can end a request or two under a fifth, never over.

**Tiny example.** IDs 12 and 480 are both "switch the hallway lamp off". They are one unit: if 12 is dev, so is 480.

## Comparing markets

### The paired English control

**Choice.** Each market's task success is reported on that market's own test requests, with n. Beside it goes en-US scored on the same requests, the ones both markets have, and the paired difference with its CI. Markets are compared by that paired gap. They are never ranked by raw success.

**Why.** The markets do not share one request set. Each keeps its own subset of MASSIVE's test requests, and very few requests are in every market (the table "Tool-call requests by market" in `docs/DATA.md`). A market whose subset happens to hold easier requests would look better than one with harder requests, for a reason that has nothing to do with the language. Nearly every request of a market also exists in English, so English on the same requests is a like-for-like baseline.

**What it does not fix.** The gap to English compares a translated request with its English original. It says how much worse a market does than English on those requests. It does not make two non-English markets directly comparable on absolute success, since each gap is measured on a different set.

**Tiny example.** A market has requests 3, 5 and 9, and English has 3, 5, 9 and 20. The market scores 2 of 3. English is scored on 3, 5 and 9 only, and scores 3 of 3. The paired gap is one request in three; request 20 plays no part.

## What counts

### Speech-MASSIVE: two flags, two rules

**Choice.** Speech-MASSIVE marks recordings in two ways, and each gets its own rule. The rule was fixed on 2026-11-14, before any result existed.

- `is_transcript_reported`: a speaker found the text itself wrong. These recordings stay in the headline numbers. Each market gets one extra row without them.
- `is_validated` false: the audio may not match the text. These recordings are left out of the headline numbers and counted per market. Each market gets one extra row with them included.

**Why they differ.** An error rate compares what was said with a reference. When the text reads wrong but the speaker read it as written, the reference still matches the audio: the recording is a fair test, of an awkward sentence. Dropping those would remove the hard sentences and make a market look better than it is. When the audio was not validated, the speaker may have said something else, and every difference would be counted against the recognizer. That is a fault in the test, not in the system.

**Why both extra rows.** The rule is a judgment, so each market shows what the other choice would have given. If the two extra rows sit close to the headline, the rule did not matter. If they don't, the reader can see by how much.

**How it is built.** A reported Speech-MASSIVE slice holds the validated recordings. The unvalidated ones are in a supplement slice (`es-es/smassive/unvalidated`, `fr-fr/smassive/unvalidated`; the other two markets have none), which has no thresholds and is never reported on its own. `is_transcript_reported` is kept in each manifest line, so the row without those recordings is a filter at scoring time. Both rows are in the score file under the market's slice (`flag_rows`), each with the headline metric, its interval and its n. The table "Speech-MASSIVE: flagged recordings by market" in `docs/DATA.md` gives the counts.

**When a row is left out.** The row without reported transcripts, set beside the headline, gives the removed recordings' own counts by subtraction. So it is written only when at least 10 recordings are removed and at least 10 stay; otherwise the file says why it is missing. On dev that leaves Korean and Portuguese without it. The row with unvalidated audio adds nothing that the supplement slice's own entry does not already say; a market with no unvalidated recordings has none.

**SLURP.** SLURP has one such field, each recording's `status`. Only recordings marked `correct`, in both of its files, are used.

**Tiny example.** A market has 100 recordings of requests. Four have unvalidated audio, and ten others have a reported transcript. The headline is scored on 96. The row "without reported transcripts" is scored on 86, and the row "with unvalidated audio" on all 100.

### Assistant-request slices are not capped

**Choice.** A slice is capped at 1,000 utterances per split. The slices of assistant requests (Speech-MASSIVE, SLURP, and later the synthetic and anchor sets) are not capped, in dev or in test. Speech-only slices keep the cap.

**Why.** In a speech-only slice the utterance is the unit, and a seeded sample of a large pool loses nothing but precision. In an assistant slice the request is the unit: every request has a gold call, and the speech cost is a paired difference per request. The cap is stratified by speaker, so it dropped requests outright; in SLURP, a good share of the English test requests were left with no recording at all.

**Tiny example.** A request recorded by three speakers has three recordings. Uncapped, all three are scored. Capped by speaker, some requests kept one recording and others none.

### es-ES: a wording, and two slices by birthplace

**Choice.** `es-es/smassive` is described everywhere as Spain-Spanish wording read mostly by speakers born elsewhere. Beside it are two slices of the same recordings by the speaker's country of birth, `es-es/smassive/born-mexico` and `es-es/smassive/born-spain`. They are labeled by birthplace, never as an accent.

**Why.** "es-ES" is the locale of the text the speakers were shown. The speaker metadata says where each speaker was born, and Spain is not the largest group (the tables in `docs/DATA.md`). A result on the pooled slice is therefore not a result for the Spanish of Spain. The metadata gives a country of birth and a country of residence; it does not say how anyone sounds, so the slices claim only what the metadata says.

**Their lists are withheld.** A list of the recordings whose speaker was born in Mexico says where each of those speakers was born, which is a per-speaker attribute. So the two lists are built locally and never committed; git holds the rule, the counts and a checksum of each list (`docs/DATA.md`).

**Other markets.** fr-FR includes a Canada-born group, and ko-KR is native speakers living abroad. Both are stated beside the results and in the limitations, from each slice's note in `configs/slices.yaml`. Neither gets a slice: the Canada-born group is under the reporting minimum, and too few ko-KR speakers live in Korea.

**Caveats.** Both birthplace slices read Spain's wording, so neither is Mexican Spanish as an assistant in Mexico would hear it: vocabulary and forms of address are Spain's. The Spain-born slice has fewer than 30 speakers and is `low-n`: it can show a direction, never a headline claim.

## Runs and score files

### Transcribe once, score many times

**Choice.** A run stores what the recognizer wrote, untouched, in `hyps.jsonl`: one line per recording. `asr-eval score` reads those lines and writes `scores.json`. The score file holds no timestamp, so scoring the same hypotheses again gives the same bytes, and `asr-eval score RUN_ID --check` fails when the file on disk is not what scoring gives now.

**Why.** A normalization rule can change after a run. The hypotheses are then scored again, not transcribed again. And a number in a score file that was typed by hand no longer matches what `--check` computes.

### A missing hypothesis is not an empty one

**Choice.** An empty hypothesis is a result: it is all deletions, and each slice counts its empty hypotheses. A missing hypothesis is an unfinished run. `score` refuses a run that is not complete, and it refuses a slice in which any recording has no line.

**Tiny example.** Reference `paint the gate lilac`, hypothesis empty: four deletions. The same recording with no line at all: the run is refused, and nothing is scored.

### One transcript per recording

**Choice.** A recording that sits in two slices is transcribed once and scored in each. So a recording has one forced language, whatever slices hold it: each slice has a decode language in `configs/slices.yaml`, its own language unless it says otherwise, and the runner stops if two slices disagree about a recording they share.

**What it means for ASCEND.** Every ASCEND slice is decoded as Chinese in forced runs, the English-tagged one included (`zh-en/ascend/en`). The tag is a gold label that a deployed system would not have. That slice's `language` is still `en`: it is scored as English words. Its forced-run error rate is the cost of telling a recognizer the wrong language; the auto-detect run shows the other side.

**The decode language belongs to the run.** A score file states what the run was decoded as, from the run's own record. If `configs/slices.yaml` has since changed a slice's decode language, scoring that run is refused: the transcripts are what they are.

### Same batches, same transcripts

**Choice.** The batches of a run are a pure function of its recordings and its batch size: one language per batch, longest recordings first. The batch size is part of a run's identity. A resumed run decodes the batches an uninterrupted one would; a batch that was half-written when the run died is decoded again whole.

**Why.** In half precision a transcript can depend on which recordings share its batch. The same clips decoded in batches of 16 and in batches of 64 did not give the same text everywhere. With the same recordings and batch size, the batches are the same, and so are the transcripts.

**How it is checked.** `scripts/determinism_check.py` transcribes the same 50 dev clips twice, and a third time with a kill and a resume, and counts the transcripts that differ. It runs before a model's first full run. Any difference stops the work.

**What follows.** Two runs are compared on the same recordings with the same batch size. What was measured is the batch size: 64 against 16. A run of two slices and a run of every slice also cut different batches at the same size; in the one such pair compared, no transcript differed, which is one observation and not a guarantee.

### What a score file holds, and what it never holds

**Holds, per slice:**
- one row per metric: the headline, what stands beside it (reading-level CER for Japanese) and the sensitivity rows, each with its rate, interval, counts and the label of its normalization options;
- n: utterances, clusters and their kind, speakers (none for FLEURS), seconds, and the `low-n` flag;
- the headline row again by duration bucket, and for mixed text the code-switching breakdown (not for a withheld slice: below);
- for a Speech-MASSIVE market, its two flag rows (What counts, above);
- the parentheses rule and the number rule that were used, and whether each is frozen. A rule is in the file only if its rows were computed with it, and each row says what it did with numbers (`numbers`: `normalized` or `as_written`). A number rule that a language can't follow (`normalized` where there is no step) stops the file: it would record a rule that its rows did not use;
- the manifest hash, a digest of the references, and the normalizer and metric versions.

**The manifest hash** is the SHA-256 of a slice's ID list: its header and one line per recording, with the ID, the speaker where it may be shared, and the duration. It is in the build report, in every run's identity and in every score file, and one function makes it for all three (`id_list`). The license line that the lists of Speech-MASSIVE and SLURP start with is not hashed. It is wording, and a reworded license or citation in `configs/slices.yaml` must not make a stored run unscorable: `asr-eval data check` reports a list whose line is stale, and no run is stopped by it. Until 2026-11-16 the line was hashed; the hashes of those two sources' slices changed once when it was taken out.

**Never holds:** an utterance ID, a speaker ID, or any text.

**No figure on a few recordings.** A duration bucket rests on at least 10 recordings. A smaller one is merged with the neighbour that has fewer, until none is too small or one bucket is left, which is then the slice's own total; `4+` is `4-8` and `8+` together. Leaving a small bucket out would not hide it: it is the total less the others. The durations of a slice's recordings are committed, so a bucket of one recording would be that recording's own error counts and reference length.

**A withheld slice appears with its totals only:** no duration buckets and no other breakdown. Its recordings are a subset of a slice whose list is committed. Set beside that list, a breakdown could show which recordings are in the subset, and that is what is withheld. An early score file of a dev run did exactly that before this rule existed.

**And its totals must leave the subset hidden.** The parent's list gives each recording's duration, and the reference texts can be public, so even a total is an equation in who belongs to the subset. The check counts the groups of the parent's recordings that could be the subset, C(parent, subset), and divides by how finely the totals can tell groups apart: seconds to the millisecond times reference tokens to the unit. At least a million groups have to fit. A subset of a few recordings fails, and so does one that is nearly the whole parent. `asr-eval score` refuses to write a kept file that fails, and a test applies the same check to every committed score file and to the build report.

**Tiny example.** 20 of 40 recordings that last 100 s in all: 137,846,528,820 groups, against 100,000 values of milliseconds times 20,000 of tokens. About 69 groups fit each pair of totals: far too few. The birthplace slices are 33 and 81 of 170 dev recordings: more than 10^20 groups fit.

### The report

**Choice.** `make report` writes `docs/REPORT.md` and `docs/figures/` whole, from committed files only: run records, score files, comparison files and the configs. It scores nothing, holds no date, and gives the same bytes every time. Nobody edits it.

**What it refuses.** Each of these stops the build, with the command that makes the file again:

- A score file made under another normalizer version, metric version, frozen rule or bootstrap setting than today's.
- A comparison file that is not what its two runs' score files say. A comparison records no rule, and the normalizer version does not change when a rule does, so every rate in it has to be the rate of the same row in the run's score file. Its bootstrap settings and its gate margin have to be today's too.
- A published rate that ours is more than twice, or less than half of, when its entry has no `beyond_twofold` text that says why. A `note` about something else that differs (another Common Voice version) does not count: many entries share such a note.

**What is said beside a slice.**

- `low-n` goes with the slice in every table that shows it: in the Flags column where there is one, in the slice's cell otherwise. A figure draws it hollow.
- A slice's note from `configs/slices.yaml` stands under every table that shows the slice.
- A rule that is only the default is marked as one. `parentheses: default` means fewer than 10 of the language's dev clips were judged, or its dev references have no parentheses. `as written, not judged` means fewer than 10 of its number pairs were read. Neither is something a person found; `as written, by its rule` is.

**Which system a slice's headline shows.** The one with the lowest error rate on the slice's dev split, with its result on test. Picking the best on test would be selection on test.

**Markets.** `configs/slices.yaml` lists the markets and the order of their slices. A market is a heading: its slices are never pooled, and no table or figure puts two markets on one scale. Within a market, a figure gives each unit its own panel: a character rate and a word rate never share an axis. A comparison with English uses the as-written rows of both sides (Numbers, above), and only between word error rates.

**Published numbers.** The rates of the sanity check are the only numbers in the repo that are typed and not computed. They live in `configs/published.yaml`, each with its source and with how the source decoded and normalized, and they appear only in the sanity table, marked as published.

**Which row of ours stands beside one.** The row that is scored most like the source, chosen from what is known of the source and never from which row lands nearest its rate. The Whisper paper does not say which of FLEURS's two text fields it scored. OpenAI's own FLEURS notebook takes the pre-normalized field, which has no parentheses marks left and keeps the words that were inside them, so a Whisper-paper entry gets the row with those words kept. Where no row of ours matches a source in every respect, the entry says what still differs. A source that does not state its normalizer gets the headline row.

**Speed.** A wall-clock or an RTFx is printed only from a run whose `totals.speed_caveats` is an empty list. Memory is printed for every run.

**Figures.** Plain SVG, written without a plotting library, so the bytes do not depend on the machine. Every number a figure draws is also in a table. A `low-n` slice is drawn hollow. In the figure of two systems compared, a dot's colour reads the interval that is drawn, the relative change's.

**A test** builds the report again from the committed results and compares it with the committed file, figures included: a number typed into either fails `make check`.

### The guard on test splits

**Choice.** `asr-eval run`, `asr-eval import-hyps` and `asr-eval score` refuse a test split while any language in the selection has no frozen parentheses rule or no frozen number rule. One such language stops the whole command: a test run is never transcribed, stored or scored in part. A refused import stores nothing, as a refused run transcribes nothing.

**Why.** A rule chosen after looking at test scores would be tuned on test. With the guard the order can't be reversed: dev, then the rules, then test.

### Decoding, the same for every system

**Choice.** Greedy, with one temperature and no sampling. For Whisper each `generate` argument is stated in code: no timestamps, no temperature ladder, and none of the three thresholds (compression ratio, log-probability, no-speech) that would decode a segment again or drop it. A clip over 30 s is refused, never cut.

**Why greedy.** `qwen-asr` exposes no decoding options, and `mlx-whisper` has no beam search. Beam could not be shared by every system or matched on device. Beam-5 is measured against greedy on two dev slices, as a record of what greedy gives up. A decoding variant is refused on a test split, and Qwen3-ASR refuses one altogether: a run stored as five beams and decoded greedily would not be what it says.

**One pass per clip, checked.** Asked for no timestamps, `generate` still starts a second pass over a clip when the model writes two timestamp tokens in a row, and the tokenizer then hides them. So the adapter looks at the tokens before they are decoded: a hypothesis that holds a timestamp token, or more tokens than the limit, stops the run. None of the 13,929 dev recordings does.

**A checkpoint can't switch a fallback back on.** `generate` takes each of the three thresholds from the checkpoint's own generation config when the call leaves it unset. A checkpoint that sets one is refused when it loads.

**What is pinned is what loads.** A model's files are hashed again before every load, and a file in its folder that `configs/models.yaml` does not pin is refused.

**What differs between systems, and is stated beside their numbers.**
- Qwen3-ASR's output passes through its package's own repetition fix, which can't be turned off. Whisper's loops are left in and counted.
- Whisper reports how many tokens it wrote, so a hypothesis that reached the token limit is flagged. `qwen-asr` reports no count, so its hypotheses can't be flagged.
- Whisper runs in fp16 and Qwen3-ASR in bf16, as its README runs it.

### Speed and memory

**Choice.**
- **Model time** runs from the samples in memory to the text, measured in the process that holds the model. Reading the file is outside it. For Qwen3-ASR it includes the package's own post-processing.
- **Latency** in `hyps.jsonl` is a batch's model time divided by its size: a share, not a per-utterance measurement.
- **RTFx** is seconds of audio divided by seconds of model time, from `hyps.jsonl` alone, so it survives a crash.
- **Peak VRAM** is what torch counts in that process.

**Before a model loads,** `run` checks that nothing else holds the GPU's memory or its compute, and records what it saw. A process can take the compute with almost no memory in use, and every speed number measured beside it would be wrong. A run that goes ahead keeps the samples in its session. A run that is stopped keeps them too, in a session of its own marked `refused`, with the reasons: `run.json` then shows what stood in its way. A refused session holds no work, adds no time, and is no caveat on the sessions after it. A command that another GPU run locks out never reaches the check, and leaves nothing.

**And once the last batch is done,** the load is sampled again, because a load that arrives during a run spoils its times as surely. `run.json` then lists, under `totals.speed_caveats`, every reason not to quote the run's wall-clock or RTFx: a busy GPU at its start or its end, or a session that failed, was interrupted or was killed, since none of those sampled the GPU at its end. A killed session's time is also missing from the total; a failed or interrupted one wrote its time on the way out. An empty list means nothing speaks against quoting them. `--allow-busy-gpu` is refused for a run that is kept; a scratch run goes ahead with it and is marked.

**Memory is checked after every batch.** For Whisper every clip is padded to 30 s, so memory follows how much text is decoded, and a hypothesis that loops to the token limit can come in any batch. When nine tenths of the GPU's memory is in use the run stops: under WSL2 a batch that doesn't fit does not fail, it spills into system memory and crawls.

## The release gate

### Three outcomes per slice

**Choice.** A fix is compared with its baseline on every slice. The gate reads the change, oriented so that positive is worse, with its paired interval, against a margin from `configs/metrics.yaml`. For an error rate the change is relative and the margin is 5%. For task success the change is the drop in points and the margin is 2 points.

- **PASS:** the interval rules out a regression larger than the margin. Its upper end is at or below the margin.
- **FAIL:** the interval excludes 0 on the worse side, and the change itself is beyond the margin.
- **INCONCLUSIVE:** anything else. Also every `low-n` slice, and every slice where no change can be computed, such as an error-free baseline.

**Why three.** "No significant regression" on a small slice is not evidence of no regression. A slice with a wide interval has not been cleared, and the gate says so.

**A known limit.** Each slice is judged on its own 95% interval, and nothing is corrected for the number of slices looked at. Across a few dozen slices a FAIL or a PASS can be chance, so a single verdict is read with the rest of the table, and the gate table shows every interval.

**Tiny example.** With a 5% margin:

| Change | Interval | Outcome | Why |
|---|---|---|---|
| −10% | −15% to −4% | PASS | better, for sure |
| +2% | −1% to +4% | PASS | at worst 4% worse, inside the margin |
| +10% | +6% to +15% | FAIL | worse for sure, and beyond the margin |
| +3% | +1% to +8% | INCONCLUSIVE | worse for sure, but perhaps within the margin |
| +8% | −1% to +17% | INCONCLUSIVE | beyond the margin, but perhaps no change at all |

### The sample size that would settle it

**Choice.** An INCONCLUSIVE slice is shown with a rough estimate of how many clusters would settle it, if the change stayed where it is. It assumes an interval narrows with the square root of the number of clusters. The estimate is rounded up to two digits and is never below the `low-n` line.

**How to read it.** Wherever the number appears, the output says "rough: it assumes the observed change and spread hold". With more data the change itself will move, so the number is a scale, not a promise.

**Why.** It turns "not enough data" into a number someone can act on.

**Tiny example.** 100 speakers, change +3%, interval up to +8%, margin 5%. The upper arm is 5 points wide and has to shrink to 2: 2.5 times narrower, so 6.25 times the speakers. About 630.

### SHIP or HOLD

**Choice.** The target of a fix is a market, and a market can have several slices. SHIP needs an established gain, an improvement whose interval excludes 0, on at least one slice of the target market that is not `low-n`, and no slice anywhere that FAILs. Otherwise HOLD.

- The market's `low-n` slices are shown beside the verdict as direction only.
- If every slice of the target market is `low-n`, the verdict is HOLD, with the reason stated and the rough number of clusters that would settle it.
  - Each target slice without an established gain gets its own number: the clusters at which its interval would exclude 0, never below 30.
  - The reason quotes the smallest, and the summary lists them all, with the same "rough" note.
- INCONCLUSIVE slices do not block a SHIP: they are listed as its open risks.
- Slices whose result rests on synthetic speech are listed with their tag.

**Why.** A `low-n` interval is too narrow to trust, so such a slice can show a direction and never carry a claim. SHIP is a claim.

**Tiny example.** The target market has two slices. One has 100 speakers and improves by 10% (−15% to −4%); the other has 10 speakers and shows the same. Elsewhere one slice is flat and passes, and one is INCONCLUSIVE. The verdict is SHIP, on the first slice; the second is shown as direction only, and the INCONCLUSIVE slice is an open risk. Had the market only the 10-speaker slice, the verdict would be HOLD: it would need at least 30 speakers.
