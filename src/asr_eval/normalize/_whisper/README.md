# Whisper's English text normalizer (vendored)

`english.py`, `basic.py`, `english.json` and `LICENSE` are copied, byte for byte, from
[openai/whisper](https://github.com/openai/whisper) at commit
`86098128c0b4f24f0e2aa2994de830614b474227` (2026-08-31):

| File here | Path in openai/whisper |
|---|---|
| `english.py` | `whisper/normalizers/english.py` |
| `basic.py` | `whisper/normalizers/basic.py` |
| `english.json` | `whisper/normalizers/english.json` |
| `LICENSE` | `LICENSE` |

Copyright (c) 2022 OpenAI, MIT License (`LICENSE`). `__init__.py` and this file are ours.

**Why a copy.** English is scored with Whisper's `EnglishTextNormalizer` (`docs/METRICS.md`).
The class ships only inside the `openai-whisper` package, which pulls in a second
inference stack. A copy at a pinned commit adds two small packages (`regex`,
`more-itertools`) and freezes the behavior under our `NORM_VERSION`.

**Do not edit the copied files.** Their SHA-256 checksums are `WHISPER_SHA256` in
`src/asr_eval/normalize/en.py`, and `tests/test_normalize_en.py` re-hashes the files.
To move to a newer commit: copy the four files again, update the commit and the
checksums, re-check the English golden cases by hand, and bump `NORM_VERSION`.
