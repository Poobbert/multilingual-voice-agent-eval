"""Mandarin–English code-switching (language `zh-en`).

The text keeps its spaces: the mixed tokenizer (`asr_eval.metrics.tokenize.mixed`) counts
each Chinese character and each Latin-script word as one token. So:

- Chinese goes through the same script fold as `zh`.
- An apostrophe inside a Latin word is dropped (`don't` becomes `dont`), so a contraction
  stays one token. Any other apostrophe is punctuation.

The English parts do not go through Whisper's English normalizer: its rewrites (`do not`
for `don't`, digits for number words) would change the token count on one side of a switch.
"""

import re

from asr_eval.normalize.base import DEFAULT, NormOptions, finish, lowercase, start
from asr_eval.normalize.zh import to_simplified

_INNER_APOSTROPHE = re.compile(r"(?<=[a-z])'(?=[a-z])")


def normalize_mixed(text: str, options: NormOptions = DEFAULT) -> str:
    text = start(text, options)
    if options.script_fold:
        text = to_simplified(text)
    return finish(_INNER_APOSTROPHE.sub("", lowercase(text)))
