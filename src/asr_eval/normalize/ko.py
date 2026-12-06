"""Korean: the base steps, then every space removed.

Korean spacing varies between writers (`할 수 있다` and `할수있다`), so the metric is CER
over syllable blocks with the spaces taken out. NFKC composes a syllable that was typed as
separate jamo.
"""

from asr_eval.normalize.base import DEFAULT, NormOptions, normalize_base, remove_spaces


def normalize_ko(text: str, options: NormOptions = DEFAULT) -> str:
    return remove_spaces(normalize_base(text, options))
