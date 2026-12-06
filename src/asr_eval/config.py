"""Configs in `configs/*.yaml`, validated with pydantic.

- `configs/slices.yaml`: the evaluation matrix, the slice rules, and where each source
  comes from (pinned revisions, sizes and checksums). It also lists the markets that have
  tool-call requests.
- `configs/cv_accents.yaml`: Common Voice Spanish accent labels mapped to buckets.
- `configs/metrics.yaml`: the bootstrap, the release gate's margins, the duration buckets
  and the frozen normalization rules (docs/METRICS.md).
- `configs/models.yaml`: the decoding settings every model shares, and each model's pinned
  files.
- `configs/published.yaml`: error rates others published for the same systems, for the
  report's sanity table.

Every model rejects unknown keys, so a typo fails loudly instead of falling back to a default.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from fnmatch import fnmatchcase
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from asr_eval import settings

# A language code such as "en", "es-419" or "zh-en" (code-switching). Any code is allowed,
# so adding a language stays config-only. The normalizer and the metric are picked from
# it; a language without its own normalizer gets the base normalizer.
Language = Annotated[str, Field(pattern=r"^[a-z]{2,3}(-[a-z0-9]{2,3})?$")]
Metric = Literal["wer", "cer", "mer"]
SourceName = Literal["fleurs", "ascend", "openslr", "common_voice", "speech_massive", "slurp"]
# Speech sources: each has an adapter that `data build` turns into slices.
SOURCES: tuple[SourceName, ...] = (
    "fleurs",
    "ascend",
    "openslr",
    "common_voice",
    "speech_massive",
    "slurp",
)
# Request sources hold text and gold tool calls, no audio. `data download` fetches
# them and `data requests` reads them; `data build` doesn't.
REQUEST_SOURCES: tuple[str, ...] = ("massive_agents",)

# A language a recognizer can be told to transcribe: a plain code such as "ja" or "zh".
_DECODE_LANGUAGE = re.compile(r"^[a-z]{2,3}$")
_DIGEST = re.compile(r"^(sha256:[0-9a-f]{64}|md5:[0-9a-f]{32}|git-sha1:[0-9a-f]{40})$")
_SLICE_NAME = re.compile(r"^[a-z0-9-]+(/[a-z0-9_-]+)+$")
_MARKET = re.compile(r"^[a-z]{2,3}-[A-Z]{2}$")  # a MASSIVE locale, e.g. "ja-JP"
_MODEL_NAME = re.compile(r"^[a-z0-9]+([.-][a-z0-9]+)*$")  # it becomes part of a run ID
_VARIANT_NAME = re.compile(r"^[a-z0-9]+$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rules(Strict):
    """The slice rules: what it takes to report a slice (docs/DESIGN.md)."""

    min_speakers: int = Field(ge=1)
    min_utterances: int = Field(ge=1)
    cap: int = Field(ge=1)
    min_duration_s: float = Field(gt=0)
    max_duration_s: float = Field(gt=0)
    duration_tolerance_s: float = Field(gt=0)  # decoded audio vs source metadata
    # The low-n flag: a slice whose CI would rest on fewer clusters than this (speakers, or
    # sentences for FLEURS) is marked `low-n` wherever it appears.
    low_n_clusters: int = Field(default=30, ge=1)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("min_duration_s must be below max_duration_s")
        return self

    def duration_ok(self, duration_s: float) -> bool:
        """The duration bounds: under 0.3 s or over 30 s is excluded (both bounds are kept)."""
        return self.min_duration_s <= duration_s <= self.max_duration_s


class RemoteFile(Strict):
    """A file to download: its path relative to the source's base URL, size and digest."""

    path: str
    size: int = Field(gt=0)
    # "sha256:<hex>" or "md5:<hex>", or "git-sha1:<hex>" for Hugging Face files outside LFS.
    digest: str

    @field_validator("digest")
    @classmethod
    def _check_digest(cls, value: str) -> str:
        if not _DIGEST.fullmatch(value):
            raise ValueError(
                f"digest must be sha256:, md5: or git-sha1: plus lowercase hex: {value}"
            )
        return value

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


class Attribution(Strict):
    """What a source's license requires us to credit; data summary prints it in DATA.md."""

    license: str
    citation: str


class HfDataset(Strict):
    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")  # a commit SHA, never a branch name
    # True when the repo asks each account to accept its access conditions: downloads
    # then need HF_TOKEN, from an account that has accepted them.
    gated: bool = False
    files: list[RemoteFile]

    def file(self, path: str) -> RemoteFile:
        for remote in self.files:
            if remote.path == path:
                return remote
        raise KeyError(f"{self.repo_id}: no pinned file {path!r} in configs/slices.yaml")


class FleursSource(HfDataset, Attribution):
    """FLEURS raw TSVs and audio archives: `data/<subset>/{dev,test}.tsv` and `audio/*.tar.gz`."""


class AscendSource(HfDataset, Attribution):
    """ASCEND parquet files, re-split by conversation (docs/DATA.md)."""

    test_pairs: int = Field(ge=0)  # seeded conversation pairs added to the official-test pairs
    dev_pairs: int = Field(ge=0)


def _check_markets(markets: list[str]) -> list[str]:
    bad = [market for market in markets if not _MARKET.fullmatch(market)]
    if bad:
        raise ValueError(f"markets look like 'ja-JP': {bad}")
    dupes = [market for market, n in Counter(markets).items() if n > 1]
    if dupes:
        raise ValueError(f"markets listed more than once: {dupes}")
    return markets


class MassiveAgentsSource(HfDataset, Attribution):
    """MASSIVE-Agents: per market, `<folder>/<market>/{input,golden}.jsonl`.

    Adding a market is config-only: pin its two files and add it to `markets`.
    """

    folder: str  # which of the repo's request sets to use
    markets: list[str]
    # The dev subset: one in `dev_one_in` of the distinct MASSIVE IDs of `dev_markets`,
    # drawn once, spread across functions, and the same IDs in every market. A market added
    # later is not in `dev_markets`, so it can't move the draw.
    dev_one_in: int = Field(ge=2)
    dev_markets: list[str]

    @field_validator("markets")
    @classmethod
    def _check_market_list(cls, value: list[str]) -> list[str]:
        return _check_markets(value)

    def market_files(self, market: str) -> list[str]:
        return [f"{self.folder}/{market}/{name}" for name in ("input.jsonl", "golden.jsonl")]

    @model_validator(mode="after")
    def _check_pins(self) -> Self:
        pinned = {remote.path for remote in self.files}
        missing = [
            p for market in self.markets for p in self.market_files(market) if p not in pinned
        ]
        if missing:
            raise ValueError(f"pin these MASSIVE-Agents files first: {missing}")
        unknown = [market for market in self.dev_markets if market not in self.markets]
        if unknown or not self.dev_markets:
            raise ValueError(f"dev_markets must name some of the markets; unknown: {unknown}")
        return self


class SpeechMassiveSource(HfDataset, Attribution):
    """Speech-MASSIVE's test repo: `<market>/test-*.parquet`, real speech for MASSIVE's test
    requests. Evaluation only (CC BY-NC-SA, and it is the test instrument)."""

    def market_files(self, market: str) -> list[RemoteFile]:
        return [remote for remote in self.files if remote.path.startswith(f"{market}/test-")]


class SlurpSource(Attribution):
    """SLURP: real English recordings of the requests MASSIVE's en-US text was built from.

    The text and speaker metadata come from its GitHub repo at a pinned commit; the audio
    is one archive on Zenodo. Evaluation only (its audio is CC BY-NC).
    """

    repo: str  # the GitHub repository, e.g. "pswietojanski/slurp"
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: list[RemoteFile]  # dataset/slurp/test.jsonl and metadata.json
    audio_base: str  # the folder URL the archive sits in
    audio: RemoteFile  # the archive of real recordings
    # Zenodo throttles each connection, so the archive is fetched as parallel byte ranges.
    audio_connections: int = Field(ge=1, le=32)
    market: str  # the MASSIVE-Agents market whose requests these recordings are

    def file(self, name: str) -> RemoteFile:
        for remote in self.files:
            if remote.name == name:
                return remote
        raise KeyError(f"slurp: no pinned file {name!r} in configs/slices.yaml")


class OpenSlrCorpus(Strict):
    resource: int  # the OpenSLR resource number, e.g. 61
    files: list[RemoteFile]


class OpenSlrSource(Attribution):
    """OpenSLR 61 and 71–75, split by speaker: `test_speakers` and `dev_speakers` per country."""

    mirrors: list[str] = Field(min_length=1)
    test_speakers: int = Field(ge=1)
    dev_speakers: int = Field(ge=1)
    exclude_speakers: dict[str, str] = {}  # speaker ID -> reason
    corpora: dict[str, OpenSlrCorpus]  # country code -> corpus


class CvDataset(Strict):
    mdc_id: str
    file: RemoteFile  # path is the archive's file name


class CommonVoiceSource(Attribution):
    api_url: str
    release: str  # the top folder inside every archive, e.g. "cv-corpus-27.0-2026-09-11"
    datasets: dict[str, CvDataset]  # Common Voice locale -> dataset


class Sources(Strict):
    fleurs: FleursSource
    ascend: AscendSource
    openslr: OpenSlrSource
    common_voice: CommonVoiceSource
    massive_agents: MassiveAgentsSource
    speech_massive: SpeechMassiveSource
    slurp: SlurpSource


class SliceBase(Strict):
    name: str
    language: Language  # picks the normalizer and metric
    locale: str
    metric: Metric
    priority: bool = False  # the build stops if a priority slice can't be reported
    # "comparability" slices are built for checks against published numbers only: no
    # thresholds, never in the main tables. A "supplement" slice holds recordings that are
    # left out of a reported slice and are scored only for one extra row with them included.
    role: Literal["reported", "comparability", "supplement"] = "reported"
    # What a reader must be told wherever this slice's results appear, and in the
    # limitations: who its speakers are when the name doesn't say.
    note: str | None = None
    # The language a recognizer is told to transcribe in forced runs. None: the slice's
    # own language. A code-switching slice has to say: every ASCEND slice says zh, the
    # English-tagged one included, because the tag is a gold label that a deployed system
    # would not have.
    decode_language: str | None = None

    @property
    def forced_language(self) -> str:
        return self.language if self.decode_language is None else self.decode_language

    @model_validator(mode="after")
    def _check_forced_language(self) -> Self:
        if not _DECODE_LANGUAGE.fullmatch(self.forced_language):
            raise ValueError(
                f"{self.name}: {self.forced_language!r} is not a language a recognizer can be"
                " told to transcribe; set decode_language to a plain code such as 'zh'"
            )
        return self

    @property
    def withheld(self) -> bool:
        """True when the slice's list of recordings may not be committed: it would say
        something about each recording's speaker. Such a list is built locally, and only
        its rule, its counts and its checksum go into git."""
        return False

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _SLICE_NAME.fullmatch(value):
            raise ValueError(f"slice names look like 'es/slr/ar': {value!r}")
        return value


class FleursSlice(SliceBase):
    source: Literal["fleurs"]
    subset: str  # the FLEURS config code, e.g. "en_us"


class OpenSlrSlice(SliceBase):
    source: Literal["openslr"]
    country: str  # a key of sources.openslr.corpora


class CommonVoiceSlice(SliceBase):
    source: Literal["common_voice"]
    cv_locale: str  # a key of sources.common_voice.datasets
    bucket: str | None = None  # an accent bucket from configs/cv_accents.yaml; None: every clip


class AscendSlice(SliceBase):
    source: Literal["ascend"]
    tag: Literal["zh", "en", "mixed"] | None = None  # the utterance language tag; None: all
    scheme: Literal["conversation", "official"] = "conversation"  # which test split


class SpeechMassiveSlice(SliceBase):
    source: Literal["speech_massive"]
    market: str  # a Speech-MASSIVE config and MASSIVE locale, e.g. "es-ES"
    # The rule for the source's `is_validated` flag: a reported slice holds the validated
    # recordings; the others ("unvalidated": the audio may not match the text) go to a
    # supplement slice, for one extra row with them included.
    recordings: Literal["validated", "unvalidated"] = "validated"
    # Only speakers born in this country, spelled as the speaker metadata spells it. It
    # says where a speaker was born; it is not a claim about an accent.
    born: str | None = None

    @property
    def withheld(self) -> bool:
        """A birthplace list says where each recording's speaker was born."""
        return self.born is not None

    @model_validator(mode="after")
    def _check_role(self) -> Self:
        if (self.recordings == "unvalidated") != (self.role == "supplement"):
            raise ValueError(
                "a Speech-MASSIVE slice of unvalidated recordings has role 'supplement', and"
                " no other slice has"
            )
        return self


class SlurpSlice(SliceBase):
    source: Literal["slurp"]
    # Which speakers: SLURP's speaker codes say whether English is a speaker's first language.
    speakers: Literal["native", "nonnative"]


SliceSpec = Annotated[
    FleursSlice | OpenSlrSlice | CommonVoiceSlice | AscendSlice | SpeechMassiveSlice | SlurpSlice,
    Field(discriminator="source"),
]


class Market(Strict):
    """A heading of the report and the slices under it, as names or globs, in the order
    they are shown."""

    title: str
    slices: list[str] = Field(min_length=1)

    def holds(self, name: str) -> bool:
        return any(fnmatchcase(name, pattern) for pattern in self.slices)

    def position(self, name: str) -> int:
        """Which of the market's patterns the slice matches first: its place in the order."""
        return next(i for i, pattern in enumerate(self.slices) if fnmatchcase(name, pattern))


class SlicesConfig(Strict):
    seed: int
    rules: Rules
    sources: Sources
    slices: list[SliceSpec]
    # How the report groups the slices into markets. Adding a market stays config-only.
    markets: list[Market] = []

    @model_validator(mode="after")
    def _check_slices(self) -> Self:
        dupes = [name for name, n in Counter(s.name for s in self.slices).items() if n > 1]
        if dupes:
            raise ValueError(f"duplicate slice names: {dupes}")
        for spec in self.slices:
            problem = self._source_problem(spec)
            if problem:
                raise ValueError(f"{spec.name}: {problem}")
        # Slices of one source and locale can hold the same recording, and a recording is
        # transcribed once, so they share a forced language. The runner checks the
        # recordings themselves as well.
        forced: dict[tuple[str, str], tuple[str, str]] = {}
        for spec in self.slices:
            name, language = forced.setdefault(
                (spec.source, spec.locale), (spec.name, spec.forced_language)
            )
            if language != spec.forced_language:
                raise ValueError(
                    f"{name} is forced to {language!r} and {spec.name} to"
                    f" {spec.forced_language!r}: slices of one source and locale share a"
                    " forced language"
                )
        if self.markets:
            for spec in self.slices:
                found = [market.title for market in self.markets if market.holds(spec.name)]
                if spec.role == "reported" and len(found) != 1:
                    raise ValueError(
                        f"{spec.name}: a reported slice is in exactly one market, and it is in"
                        f" {found or 'none'}: see `markets` in configs/slices.yaml"
                    )
        return self

    def _source_problem(self, spec: SliceSpec) -> str | None:
        """Why a slice can't be built from the configured sources, or None."""
        if spec.priority and spec.role != "reported":
            return "a priority slice must have role 'reported'"
        if isinstance(spec, FleursSlice):
            pinned = {remote.path for remote in self.sources.fleurs.files}
            missing = [path for path in fleurs_files(spec.subset) if path not in pinned]
            return f"pin these FLEURS files first: {missing}" if missing else None
        if isinstance(spec, OpenSlrSlice) and spec.country not in self.sources.openslr.corpora:
            return f"no OpenSLR corpus {spec.country!r}"
        if (
            isinstance(spec, CommonVoiceSlice)
            and spec.cv_locale not in self.sources.common_voice.datasets
        ):
            return f"no Common Voice dataset {spec.cv_locale!r}"
        if isinstance(spec, SpeechMassiveSlice):
            if not self.sources.speech_massive.market_files(spec.market):
                return f"pin Speech-MASSIVE's {spec.market}/test-*.parquet files first"
            if spec.market not in self.sources.massive_agents.markets:
                return f"{spec.market} has no tool-call requests (sources.massive_agents.markets)"
        if (
            isinstance(spec, SlurpSlice)
            and self.sources.slurp.market not in self.sources.massive_agents.markets
        ):
            return f"{self.sources.slurp.market} has no tool-call requests"
        return None

    def slices_for(self, source: str) -> list[SliceSpec]:
        return [spec for spec in self.slices if spec.source == source]

    def market_of(self, name: str) -> Market | None:
        """The market a slice is shown under; None when the config groups nothing."""
        return next((market for market in self.markets if market.holds(name)), None)


def fleurs_files(subset: str) -> list[str]:
    """The FLEURS files a subset needs: dev and test only, as FLEURS is evaluation-only."""
    return [
        f"data/{subset}/{name}"
        for name in ("dev.tsv", "test.tsv", "audio/dev.tar.gz", "audio/test.tar.gz")
    ]


# Buckets the classifier assigns itself; cv_accents.yaml can't define them.
UNLABELED = "unlabeled"  # the clip has no accent label
MULTIPLE = "multiple"  # the labels point to more than one regional bucket
OTHER = "other"  # labels that name no single region


def accent_label_digest(label: str) -> str:
    """The SHA-256 of an accent label, exactly as the data spells it: no case folding and
    no trimming beyond what splitting a clip's labels already does."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


_LABEL_DIGEST = re.compile(r"[0-9a-f]{64}")
# An error about the accent map never repeats what it was given: if a typed label is put
# there in clear by mistake, the message must not carry it into a log.
_NO_ECHO = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class LabelBuckets(Mapping[str, str]):
    """An accent label's bucket. One of Common Voice's own predefined labels is looked up
    as it is. Any other label is something a contributor typed: it is hashed first and
    looked up by its digest, so its text is matched without being stored anywhere."""

    def __init__(self, predefined: Mapping[str, str], typed: Mapping[str, str]) -> None:
        self._predefined = dict(predefined)
        self._typed = dict(typed)

    def __getitem__(self, label: str) -> str:
        if label in self._predefined:
            return self._predefined[label]
        return self._typed[accent_label_digest(label)]

    def __iter__(self) -> Iterator[str]:
        yield from self._predefined
        yield from self._typed

    def __len__(self) -> int:
        return len(self._predefined) + len(self._typed)

    def is_predefined(self, label: str) -> bool:
        return label in self._predefined


class AccentBucket(Strict):
    """One bucket's labels.

    `predefined`: the accents Common Voice itself offers a contributor, in clear. `typed`:
    the labels contributors typed themselves, each as the SHA-256 of its exact text. No
    text a contributor typed is kept in this repo.
    """

    model_config = _NO_ECHO
    predefined: list[str] = []
    typed: list[str] = []

    @field_validator("typed")
    @classmethod
    def _typed_are_digests(cls, typed: list[str]) -> list[str]:
        bad = [entry for entry in typed if not _LABEL_DIGEST.fullmatch(entry)]
        if bad:
            raise ValueError(
                "cv_accents: a typed label is listed by its SHA-256 (64 hex digits), never"
                f" by its text; {len(bad)} entr{'y is' if len(bad) == 1 else 'ies are'} not"
            )
        return typed


class LocaleAccents(Strict):
    """One Common Voice locale's accent labels, by bucket."""

    model_config = _NO_ECHO
    buckets: dict[str, AccentBucket]

    @model_validator(mode="after")
    def _check_buckets(self) -> Self:
        if OTHER not in self.buckets:
            raise ValueError(f"cv_accents: define an {OTHER!r} bucket (it may be empty)")
        reserved = {UNLABELED, MULTIPLE} & set(self.buckets)
        if reserved:
            raise ValueError(f"cv_accents: bucket names {sorted(reserved)} are reserved")
        labels = [label for group in self.buckets.values() for label in group.predefined]
        dupes = [label for label, n in Counter(labels).items() if n > 1]
        if dupes:
            raise ValueError(f"cv_accents: labels listed more than once: {dupes}")
        digests = [digest for group in self.buckets.values() for digest in group.typed]
        digests += [accent_label_digest(label) for label in labels]
        twice = [digest[:12] for digest, n in Counter(digests).items() if n > 1]
        if twice:
            raise ValueError(f"cv_accents: digests listed more than once: {twice}")
        return self

    def label_buckets(self) -> LabelBuckets:
        return LabelBuckets(
            {label: name for name, group in self.buckets.items() for label in group.predefined},
            {digest: name for name, group in self.buckets.items() for digest in group.typed},
        )


class AccentMap(Strict):
    """Common Voice accent buckets, per locale. A locale with accent slices needs an entry."""

    model_config = _NO_ECHO
    release: str
    separator: str = "|"
    locales: dict[str, LocaleAccents]

    @model_validator(mode="after")
    def _check_labels(self) -> Self:
        for locale, accents in self.locales.items():
            for group in accents.buckets.values():
                for label in group.predefined:
                    if not label.strip() or self.separator in label:
                        raise ValueError(f"cv_accents: bad label {label!r} for {locale}")
        return self


# How the words inside parentheses are treated: dropped (Whisper's convention) or kept. For
# Chinese the answer can differ by what the parentheses hold: a phrase in Chinese characters
# is mostly read aloud and a Latin-script gloss mostly skipped, so two more values keep the
# one kind and drop the other.
Parentheses = Literal["drop", "keep", "keep_cjk", "keep_latin"]
# A number written as digits on one side and as words on the other: left as written, or
# brought to digits by the language's number step (`asr_eval.normalize.numbers`; Whisper's
# own for English). A language with no step can only be left as written.
NumberHandling = Literal["as_written", "normalized"]


class BootstrapConfig(Strict):
    """The cluster bootstrap (docs/METRICS.md)."""

    resamples: int = Field(ge=100)
    confidence: float = Field(gt=0.5, lt=1)  # a percentile interval


class GateConfig(Strict):
    """The release gate: how large a regression a slice may show and still pass."""

    error_rate_margin: float = Field(gt=0, lt=1)  # relative change in an error rate
    task_success_margin: float = Field(gt=0, lt=1)  # absolute change in task success


class Tally(Strict):
    """What a person answered on dev: the counts a frozen rule rests on."""

    yes: int = Field(ge=0)
    no: int = Field(ge=0)
    unclear: int = Field(default=0, ge=0)


class ScriptTally(Strict):
    """A language's parentheses answers by what the parentheses hold: `said_cjk` for parts
    with a Chinese character, `said_latin` for parts with none."""

    cjk: Tally
    latin: Tally


class Tallies(Strict):
    """The answers behind each frozen rule, per language: the `said` column of the
    parentheses check and the `same` column of the number pairs. A language with no entry
    was not judged, and is frozen on the default. A language whose parentheses were judged
    by script (Chinese) is under `parentheses_by_script` and not under `parentheses`."""

    parentheses: dict[Language, Tally] = {}
    parentheses_by_script: dict[Language, ScriptTally] = {}
    numbers: dict[Language, Tally] = {}

    @model_validator(mode="after")
    def _check_one_kind_of_tally(self) -> Self:
        both = sorted(set(self.parentheses) & set(self.parentheses_by_script))
        if both:
            raise ValueError(
                f"{both}: parentheses were judged in one column or by script, not both"
            )
        return self


class MetricsConfig(Strict):
    """`configs/metrics.yaml`."""

    bootstrap: BootstrapConfig
    gate: GateConfig
    # Ascending edges in seconds; n edges make n + 1 buckets (the short-utterance report).
    duration_buckets_s: list[float] = Field(min_length=1)
    # Frozen normalization rules, per language. A language that is not listed is not frozen
    # yet: it uses the default, and scoring refuses its test split. A rule is
    # frozen from what a person heard or read on dev, never from which variant gives the
    # lower error rate, and it is the same for every system. A language with too little to
    # judge on dev (under 10 judged clips, or no parentheses at all) is frozen on the
    # default by writing that here.
    parentheses: dict[Language, Parentheses] = {}
    numbers: dict[Language, NumberHandling] = {}
    # What each frozen rule was read from. A test holds every rule to the rule its tally
    # gives, so a rule can't be written here that the answers do not support.
    tallies: Tallies = Tallies()

    @field_validator("duration_buckets_s")
    @classmethod
    def _check_edges(cls, value: list[float]) -> list[float]:
        if value[0] <= 0 or any(a >= b for a, b in pairwise(value)):
            raise ValueError(f"duration bucket edges must be positive and ascending: {value}")
        return value


def valid_model_name(name: str) -> bool:
    """A name that can be part of a run ID: a configured model's, or an imported system's."""
    return bool(_MODEL_NAME.fullmatch(name))


class DecodingConfig(Strict):
    """Decoding settings, shared by every model.

    Greedy is `num_beams: 1`. Sampling, timestamps and Whisper's fallback heuristics are
    not here: they are off in code, for every run.
    """

    num_beams: int = Field(ge=1)
    max_new_tokens: int = Field(ge=1)


class PinnedModel(Strict):
    """A model on Hugging Face, pinned like a dataset: a commit and each file's digest."""

    # What a reader must be told wherever this model's results appear. It is no part of a
    # run's identity: it describes the model, and does not change a transcript.
    note: str | None = None
    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")  # a commit SHA, never a branch name
    license: str
    files: list[RemoteFile] = Field(min_length=1)
    dtype: Literal["float16", "bfloat16", "float32"]
    batch_size: int = Field(ge=1)
    # True for whisper-tiny, which only `make smoke` uses: its runs go to scratch.
    smoke_only: bool = False

    @property
    def download_bytes(self) -> int:
        return sum(remote.size for remote in self.files)


class WhisperModel(PinnedModel):
    backend: Literal["whisper_hf"]
    attention: Literal["sdpa", "eager"] = "sdpa"


class Qwen3AsrModel(PinnedModel):
    backend: Literal["qwen3_asr"]


class MockModelSpec(Strict):
    """The CPU stand-in that the runner's tests use. Its runs always go to scratch."""

    backend: Literal["mock"]
    batch_size: int = Field(ge=1)


ModelSpec = Annotated[WhisperModel | Qwen3AsrModel | MockModelSpec, Field(discriminator="backend")]


class WorkerConfig(Strict):
    """A side environment under `envs/` and what its worker must report."""

    env: str  # the folder's name under envs/
    # Package versions the worker reports at start. A run refuses anything else, so a
    # changed side environment can't pass for the one a baseline ran on.
    expect: dict[str, str]


class Qwen3AsrSettings(Strict):
    worker: WorkerConfig
    # qwen-asr forces a language by name. Keys are decode languages.
    language_names: dict[str, str]


class ModelsConfig(Strict):
    """`configs/models.yaml`."""

    decoding: DecodingConfig
    # Named settings that differ from `decoding` on purpose. A run with one is an
    # experiment: it never lands in results/runs/.
    variants: dict[str, DecodingConfig] = {}
    qwen3_asr: Qwen3AsrSettings
    models: dict[str, ModelSpec]

    @model_validator(mode="after")
    def _check_names(self) -> Self:
        for name in self.models:
            if not _MODEL_NAME.fullmatch(name):
                raise ValueError(f"model names look like 'whisper-large-v3': {name!r}")
        for name, variant in self.variants.items():
            if not _VARIANT_NAME.fullmatch(name):
                raise ValueError(f"variant names are lowercase letters and digits: {name!r}")
            if variant == self.decoding:
                raise ValueError(f"variant {name!r} equals the default decoding")
        return self

    def model(self, name: str) -> ModelSpec:
        if name not in self.models:
            raise KeyError(f"no model {name!r} in configs/models.yaml: {sorted(self.models)}")
        return self.models[name]

    def decoding_for(self, variant: str | None) -> DecodingConfig:
        if variant is None:
            return self.decoding
        if variant not in self.variants:
            raise KeyError(f"no decoding variant {variant!r}: {sorted(self.variants)}")
        return self.variants[variant]


def _load_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_slices_config(path: Path | None = None) -> SlicesConfig:
    return SlicesConfig.model_validate(_load_yaml(path or settings.CONFIGS_DIR / "slices.yaml"))


def load_accent_map(path: Path | None = None) -> AccentMap:
    return AccentMap.model_validate(_load_yaml(path or settings.CONFIGS_DIR / "cv_accents.yaml"))


def load_metrics_config(path: Path | None = None) -> MetricsConfig:
    return MetricsConfig.model_validate(_load_yaml(path or settings.CONFIGS_DIR / "metrics.yaml"))


def load_models_config(path: Path | None = None) -> ModelsConfig:
    return ModelsConfig.model_validate(_load_yaml(path or settings.CONFIGS_DIR / "models.yaml"))


class PublishedNumber(Strict):
    """An error rate someone else published for a system we run, and how they got it.

    It is the one kind of number in this repo that is typed and not computed here. It
    appears only in the report's sanity table, marked as published, beside the row of ours
    that is scored most like it."""

    system: str  # the model of ours it stands beside: a model in configs/models.yaml
    # Whose rate it is, when it is not that model's: another system on the same test set,
    # shown as a reference point and not as a check on our run of the same model.
    whose: str | None = None
    slice: str  # the slice of ours that holds the same test set, or the nearest to it
    row: str  # the score row of ours scored most like the source: "wer", "cer_no_script_fold"
    percent: float = Field(ge=0)  # as the source prints it
    # The source's own digits, where a number can't carry them: "5.20" prints a final zero.
    printed: str | None = None
    source: str  # the paper or page, and the table in it
    url: str
    decoding: str  # how the source decoded
    normalizer: str  # how the source normalized its text, and what it counted
    # What else differs from our run: the test set, the model's version.
    note: str | None = None
    # Why ours is more than twice or less than half of it, where that is so: what the
    # examples behind the number showed. The report is not built while such a gap has none,
    # and a `note` about something else does not stand in for it.
    beyond_twofold: str | None = None

    @model_validator(mode="after")
    def _check_printed(self) -> Self:
        if self.printed is not None and float(self.printed) != self.percent:
            raise ValueError(f"printed {self.printed!r} is not the number {self.percent}")
        return self


class PublishedConfig(Strict):
    """`configs/published.yaml`."""

    # What several entries share (a source, its decoding, its normalizer), written once and
    # merged into each entry by a YAML anchor. Nothing reads it but the YAML parser.
    shared: dict[str, dict[str, object]] = {}
    published: list[PublishedNumber] = []


def load_published_config(path: Path | None = None) -> PublishedConfig:
    return PublishedConfig.model_validate(
        _load_yaml(path or settings.CONFIGS_DIR / "published.yaml")
    )
