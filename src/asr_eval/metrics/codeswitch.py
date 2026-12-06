"""The code-switching breakdown for mixed Mandarin–English utterances (docs/METRICS.md).

A mixed error rate says how much went wrong. This says where: on the Chinese characters,
on the English words, or at the places where the speaker switches language.

- **By script.** A substitution or a deletion belongs to the script of the reference token;
  an insertion to the script of the inserted token. The parts add up to the total.
- **Switch points.** A switch point is a place in the reference where a CJK token and a
  Latin-script token stand side by side. The two tokens are "beside a switch". Errors at
  switch points are the substitutions and deletions on those tokens, plus the insertions
  that fall into the gap between them.
- **Cross-script substitutions.** A Latin-script word replaced by a CJK character, or the
  other way round: the recognizer wrote the right thing in the wrong language, or
  translated it.

A digit run or any other token is "other": it is not a switch of language.
"""

from dataclasses import dataclass, fields

from asr_eval.metrics.rates import UtteranceScore
from asr_eval.metrics.tokenize import token_class

_SCRIPTS = ("cjk", "latin")


def _script(token: str) -> str:
    kind = token_class(token)
    return kind if kind in _SCRIPTS else "other"


def _ratio(errors: int, tokens: int) -> float | None:
    return errors / tokens if tokens else None


@dataclass(frozen=True)
class SwitchCounts:
    """Counts for one utterance, or summed over many."""

    cjk_tokens: int = 0  # reference tokens by script
    latin_tokens: int = 0
    other_tokens: int = 0
    cjk_errors: int = 0  # errors by script; the three add up to all errors
    latin_errors: int = 0
    other_errors: int = 0
    switch_points: int = 0
    switch_tokens: int = 0  # reference tokens beside a switch point
    switch_errors: int = 0  # errors on them, and insertions into the gap
    cross_script_subs: int = 0

    def __add__(self, other: "SwitchCounts") -> "SwitchCounts":
        return SwitchCounts(
            *(getattr(self, field.name) + getattr(other, field.name) for field in fields(self))
        )

    @property
    def ref_tokens(self) -> int:
        return self.cjk_tokens + self.latin_tokens + self.other_tokens

    @property
    def errors(self) -> int:
        return self.cjk_errors + self.latin_errors + self.other_errors

    @property
    def cjk_error_rate(self) -> float | None:
        return _ratio(self.cjk_errors, self.cjk_tokens)

    @property
    def latin_error_rate(self) -> float | None:
        return _ratio(self.latin_errors, self.latin_tokens)

    @property
    def switch_error_rate(self) -> float | None:
        """Errors at switch points per reference token beside one."""
        return _ratio(self.switch_errors, self.switch_tokens)

    @property
    def away_error_rate(self) -> float | None:
        """The same rate over everything that is not at a switch point."""
        return _ratio(self.errors - self.switch_errors, self.ref_tokens - self.switch_tokens)


def breakdown(score: UtteranceScore) -> SwitchCounts:
    """Where one utterance's errors fall. Meant for mixed tokens (`metric: mer`)."""
    ref_scripts = [_script(token) for token in score.ref]
    hyp_scripts = [_script(token) for token in score.hyp]

    def is_switch(left: int) -> bool:
        """Whether reference tokens `left` and `left + 1` are a CJK and a Latin token."""
        if left < 0 or left + 1 >= len(ref_scripts):
            return False
        return {ref_scripts[left], ref_scripts[left + 1]} == set(_SCRIPTS)

    beside_switch = [is_switch(i - 1) or is_switch(i) for i in range(len(ref_scripts))]
    tokens = dict.fromkeys(("cjk", "latin", "other"), 0)
    errors = dict.fromkeys(("cjk", "latin", "other"), 0)
    for script in ref_scripts:
        tokens[script] += 1
    switch_errors = cross_script = 0
    last_ref = -1  # the reference token before the current position
    for op in score.ops:
        if op.kind == "ins":
            assert op.hyp is not None
            errors[hyp_scripts[op.hyp]] += 1
            switch_errors += is_switch(last_ref)
            continue
        assert op.ref is not None
        last_ref = op.ref
        if op.kind == "match":
            continue
        errors[ref_scripts[op.ref]] += 1
        switch_errors += beside_switch[op.ref]
        if op.kind == "sub":
            assert op.hyp is not None
            cross_script += {ref_scripts[op.ref], hyp_scripts[op.hyp]} == set(_SCRIPTS)
    return SwitchCounts(
        cjk_tokens=tokens["cjk"],
        latin_tokens=tokens["latin"],
        other_tokens=tokens["other"],
        cjk_errors=errors["cjk"],
        latin_errors=errors["latin"],
        other_errors=errors["other"],
        switch_points=sum(is_switch(i) for i in range(len(ref_scripts) - 1)),
        switch_tokens=sum(beside_switch),
        switch_errors=switch_errors,
        cross_script_subs=cross_script,
    )
