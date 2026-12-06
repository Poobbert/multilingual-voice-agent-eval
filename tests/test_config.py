"""configs/*.yaml load and validate, and the validators catch the mistakes they target."""

import copy

import pytest
import yaml
from pydantic import ValidationError

from asr_eval import settings
from asr_eval.config import (
    AccentMap,
    AscendSlice,
    CommonVoiceSlice,
    FleursSlice,
    MetricsConfig,
    ModelsConfig,
    Rules,
    SlicesConfig,
    accent_label_digest,
    fleurs_files,
    load_accent_map,
    load_metrics_config,
    load_models_config,
    load_slices_config,
)


@pytest.fixture(scope="module")
def raw_config():
    return yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text())


def test_repo_slices_config_loads():
    config = load_slices_config()
    names = [spec.name for spec in config.slices]
    assert "es/cv/mexico" in names
    assert config.rules.cap == 1000
    mexico = next(spec for spec in config.slices if spec.name == "es/cv/mexico")
    assert isinstance(mexico, CommonVoiceSlice)
    assert mexico.priority


def test_repo_slices_cover_plan_a1():
    names = {spec.name for spec in load_slices_config().slices}
    expected = {
        "en/fleurs",
        "es-419/fleurs",
        "ja/fleurs",
        "zh/fleurs",
        *(f"es/slr/{c}" for c in ("ar", "cl", "co", "pe", "pr", "ve")),
        "zh-en/ascend/zh",
        "zh-en/ascend/en",
        "zh-en/ascend/mixed",
        "ja/cv",
        "zh/cv",
        "ko/fleurs",
        "fr/fleurs",
        "pt-br/fleurs",
        "zh-tw/cv",
        *(f"{market}/smassive" for market in ("es-es", "fr-fr", "ko-kr", "pt-pt")),
        "en/slurp/native",
        "en/slurp/nonnative",
    }
    assert expected <= names


def test_repo_accent_map_loads_and_matches_cv_slices():
    accent_map = load_accent_map()
    config = load_slices_config()
    for spec in config.slices:
        if isinstance(spec, CommonVoiceSlice) and spec.bucket is not None:
            assert spec.bucket in accent_map.locales[spec.cv_locale].buckets, spec.name
    assert accent_map.locales["es"].label_buckets()["México"] == "mexico"


def test_comparability_slice_is_the_official_ascend_test():
    config = load_slices_config()
    (official,) = [s for s in config.slices if s.role == "comparability"]
    assert isinstance(official, AscendSlice)
    assert official.scheme == "official"


def test_unknown_keys_are_rejected(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["rules"]["min_speaker"] = 5  # typo for min_speakers
    with pytest.raises(ValidationError, match="min_speaker"):
        SlicesConfig.model_validate(bad)


def test_duplicate_slice_names_are_rejected(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["slices"].append(dict(bad["slices"][0]))
    with pytest.raises(ValidationError, match="duplicate slice names"):
        SlicesConfig.model_validate(bad)


def test_fleurs_subset_needs_pinned_files(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["slices"].append(
        {
            "name": "sw/fleurs",
            "source": "fleurs",
            "subset": "sw_ke",
            "language": "en",
            "locale": "sw-KE",
            "metric": "wer",
        }
    )
    with pytest.raises(ValidationError, match="pin these FLEURS files"):
        SlicesConfig.model_validate(bad)


def test_bad_digest_is_rejected(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["sources"]["openslr"]["corpora"]["ar"]["files"][0]["digest"] = "md5:XYZ"
    with pytest.raises(ValidationError, match="digest"):
        SlicesConfig.model_validate(bad)


def test_branch_names_are_not_valid_revisions(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["sources"]["fleurs"]["revision"] = "main"
    with pytest.raises(ValidationError, match="revision"):
        SlicesConfig.model_validate(bad)


def test_priority_slice_must_be_reported(raw_config):
    bad = copy.deepcopy(raw_config)
    for spec in bad["slices"]:
        if spec["name"] == "es/cv/mexico":
            spec["role"] = "comparability"
    with pytest.raises(ValidationError, match="priority"):
        SlicesConfig.model_validate(bad)


def test_unknown_openslr_country_is_rejected(raw_config):
    bad = copy.deepcopy(raw_config)
    bad["slices"].append(
        {
            "name": "es/slr/uy",
            "source": "openslr",
            "country": "uy",
            "language": "es",
            "locale": "es-UY",
            "metric": "wer",
        }
    )
    with pytest.raises(ValidationError, match="no OpenSLR corpus"):
        SlicesConfig.model_validate(bad)


def test_slice_names_have_a_fixed_shape():
    with pytest.raises(ValidationError, match="slice names"):
        FleursSlice(
            name="EN fleurs",
            source="fleurs",
            subset="en_us",
            language="en",
            locale="en-US",
            metric="wer",
        )


@pytest.mark.parametrize(
    ("duration", "ok"), [(0.299, False), (0.3, True), (30.0, True), (30.001, False)]
)
def test_duration_bounds_keep_both_ends(duration, ok):
    rules = Rules(
        min_speakers=10,
        min_utterances=200,
        cap=1000,
        min_duration_s=0.3,
        max_duration_s=30.0,
        duration_tolerance_s=0.1,
    )
    assert rules.duration_ok(duration) is ok


def test_fleurs_files_are_dev_and_test_only():
    assert fleurs_files("en_us") == [
        "data/en_us/dev.tsv",
        "data/en_us/test.tsv",
        "data/en_us/audio/dev.tar.gz",
        "data/en_us/audio/test.tar.gz",
    ]


def accent_map(**buckets):
    """Buckets given as lists are predefined labels; a dict is taken as it is."""
    shaped = {
        name: group if isinstance(group, dict) else {"predefined": group}
        for name, group in buckets.items()
    }
    return AccentMap(release="r", locales={"es": {"buckets": {"other": {}, **shaped}}})


def test_accent_map_rejects_a_label_in_two_buckets():
    with pytest.raises(ValidationError, match="more than once"):
        accent_map(mexico=["México"], caribe=["México"])


@pytest.mark.parametrize("name", ["unlabeled", "multiple"])
def test_accent_map_reserves_bucket_names(name):
    with pytest.raises(ValidationError, match="reserved"):
        accent_map(**{name: ["x"]})


def test_accent_map_needs_an_other_bucket():
    with pytest.raises(ValidationError, match="other"):
        AccentMap(release="r", locales={"es": {"buckets": {"mexico": {"predefined": ["México"]}}}})


def test_accent_map_rejects_labels_containing_the_separator():
    with pytest.raises(ValidationError, match="bad label"):
        accent_map(mexico=["México|Caribe"])


def test_a_typed_label_is_listed_by_its_digest_and_never_by_its_text():
    typed = "de un pueblo que no existe"  # invented
    digest = accent_label_digest(typed)
    assert accent_map(mexico={"typed": [digest]}).locales["es"].label_buckets()[typed] == "mexico"
    with pytest.raises(ValidationError, match="never by its text") as refused:
        accent_map(mexico={"typed": [typed]})
    assert typed not in str(refused.value)  # the error does not repeat what was typed
    with pytest.raises(ValidationError, match="64 hex digits"):
        accent_map(mexico={"typed": [digest.upper()]})


def test_a_bucket_given_as_a_bare_list_of_labels_is_refused():
    """The old shape, where typed labels stood in clear among the predefined ones."""
    with pytest.raises(ValidationError):
        AccentMap(release="r", locales={"es": {"buckets": {"other": [], "mexico": ["México"]}}})


def test_a_digest_is_listed_once_and_not_for_a_label_that_is_also_in_clear():
    digest = accent_label_digest("de un pueblo que no existe")
    with pytest.raises(ValidationError, match="digests listed more than once"):
        accent_map(mexico={"typed": [digest]}, caribe={"typed": [digest]})
    with pytest.raises(ValidationError, match="digests listed more than once"):
        accent_map(mexico={"predefined": ["México"], "typed": [accent_label_digest("México")]})


def test_the_repo_s_accent_map_holds_no_typed_label_in_clear():
    """Only Common Voice's own predefined labels are in clear, and their count is pinned:
    a twelfth label in clear would be something a contributor typed, or a change to look at."""
    es = load_accent_map().locales["es"]
    clear = [label for group in es.buckets.values() for label in group.predefined]
    assert len(clear) == 11
    assert sum(len(group.typed) for group in es.buckets.values()) == 94
    assert not es.buckets["other"].predefined


def test_any_language_code_is_allowed_so_new_languages_are_config_only(raw_config):
    # Adding a language or market is config-only. Swahili FLEURS needs only its pins.
    raw = copy.deepcopy(raw_config)
    raw["sources"]["fleurs"]["files"] += [
        {"path": path, "size": 1, "digest": "git-sha1:" + "0" * 40}
        for path in fleurs_files("sw_ke")
    ]
    raw["slices"].append(
        {
            "name": "sw/fleurs",
            "source": "fleurs",
            "subset": "sw_ke",
            "language": "sw",
            "locale": "sw-KE",
            "metric": "wer",
        }
    )
    # Still config only: the report needs to be told which market the new slice is shown
    # under, in the same file. Without that line the config does not load.
    with pytest.raises(ValidationError, match="sw/fleurs: a reported slice is in exactly one"):
        SlicesConfig.model_validate(raw)
    raw["markets"].append({"title": "Swahili", "slices": ["sw/*"]})
    assert SlicesConfig.model_validate(raw).slices[-1].language == "sw"


@pytest.mark.parametrize("bad", ["", "English", "e", "zh_en", "zh-EN"])
def test_language_codes_are_validated(raw_config, bad):
    raw = copy.deepcopy(raw_config)
    raw["slices"][0]["language"] = bad
    with pytest.raises(ValidationError, match="language"):
        SlicesConfig.model_validate(raw)


def test_accent_maps_are_per_locale():
    both = AccentMap(
        release="r",
        locales={
            "es": {"buckets": {"mexico": {"predefined": ["México"]}, "other": {}}},
            "pt": {"buckets": {"brasil": {"predefined": ["Brasil"]}, "other": {}}},
        },
    )
    assert both.locales["pt"].label_buckets() == {"Brasil": "brasil"}


def test_repo_metrics_config_loads():
    config = load_metrics_config()
    assert config.bootstrap.resamples == 10_000
    assert config.bootstrap.confidence == 0.95
    assert config.gate.error_rate_margin == 0.05
    assert config.gate.task_success_margin == 0.02
    assert config.duration_buckets_s == [1, 2, 4, 8]


def test_no_normalization_rule_is_frozen_without_a_logged_decision():
    """A rule is frozen from what a person heard or read on dev (docs/METRICS.md). Whoever
    adds or changes one here updates this test in the same commit, with the tally beside
    the rule in `configs/metrics.yaml`. The rules below were frozen from a listener's and a
    reviewer's answers, before any test recording was transcribed."""
    config = load_metrics_config()
    assert config.parentheses == {
        "en": "keep",
        "es": "keep",
        "fr": "drop",
        "ja": "drop",
        "ko": "drop",
        "pt": "drop",
        "zh": "keep_cjk",
        "zh-en": "drop",
    }
    assert config.numbers == {
        "en": "normalized",
        "es": "normalized",
        "fr": "normalized",
        "ja": "as_written",
        "ko": "as_written",
        "pt": "normalized",
        "zh": "as_written",
        "zh-en": "as_written",
    }
    # Every language a slice is scored in has both rules: a test split needs them all.
    languages = {spec.language for spec in load_slices_config().slices}
    assert set(config.parentheses) == set(config.numbers) == languages


def _metrics(**changes):
    raw = {
        "bootstrap": {"resamples": 1000, "confidence": 0.95},
        "gate": {"error_rate_margin": 0.05, "task_success_margin": 0.02},
        "duration_buckets_s": [1, 2],
    }
    return MetricsConfig.model_validate({**raw, **changes})


def test_metrics_rules_are_per_language():
    config = _metrics(parentheses={"zh": "keep", "en": "drop"}, numbers={"es": "as_written"})
    assert config.parentheses["zh"] == "keep"
    assert config.numbers == {"es": "as_written"}


@pytest.mark.parametrize(
    "changes",
    [
        {"duration_buckets_s": []},
        {"duration_buckets_s": [2, 1]},
        {"duration_buckets_s": [1, 1]},
        {"duration_buckets_s": [0, 1]},
        {"parentheses": {"zh": "sometimes"}},
        {"parentheses": {"Chinese": "keep"}},
        {"numbers": {"es": "digits"}},
        {"bootstrap": {"resamples": 10, "confidence": 0.95}},
        {"bootstrap": {"resamples": 1000, "confidence": 95}},
        {"gate": {"error_rate_margin": 0, "task_success_margin": 0.02}},
        {"gate": {"error_rate_margin": 0.05}},
        {"margin": 0.05},
    ],
)
def test_metrics_config_rejects_bad_values(changes):
    with pytest.raises(ValidationError):
        _metrics(**changes)


def test_every_ascend_slice_is_forced_to_chinese_and_the_rest_to_their_own_language():
    # The English-tagged slice too. Its `language` still picks the normalizer.
    config = load_slices_config()
    forced = {spec.name: spec.forced_language for spec in config.slices}
    ascend = {name: lang for name, lang in forced.items() if name.startswith("zh-en/")}
    assert ascend == {
        "zh-en/ascend/zh": "zh",
        "zh-en/ascend/en": "zh",
        "zh-en/ascend/mixed": "zh",
        "zh-en/ascend-official": "zh",
    }
    english = next(spec for spec in config.slices if spec.name == "zh-en/ascend/en")
    assert english.language == "en"
    for spec in config.slices:
        if spec.source != "ascend":
            assert spec.decode_language is None
            assert spec.forced_language == spec.language


def _ascend_index(raw, name):
    return next(i for i, spec in enumerate(raw["slices"]) if spec["name"] == name)


def test_a_code_switching_slice_has_to_name_its_decode_language(raw_config):
    raw = copy.deepcopy(raw_config)
    for spec in raw["slices"]:
        if spec["source"] == "ascend":
            spec.pop("decode_language")
    with pytest.raises(ValidationError, match="set decode_language"):
        SlicesConfig.model_validate(raw)


@pytest.mark.parametrize("bad", ["zh-en", "Chinese", "z", ""])
def test_a_decode_language_is_a_plain_code(raw_config, bad):
    raw = copy.deepcopy(raw_config)
    raw["slices"][_ascend_index(raw, "zh-en/ascend/zh")]["decode_language"] = bad
    with pytest.raises(ValidationError):
        SlicesConfig.model_validate(raw)


def test_slices_of_one_source_and_locale_share_a_forced_language(raw_config):
    # They can hold the same recording, and a recording is transcribed once.
    raw = copy.deepcopy(raw_config)
    raw["slices"][_ascend_index(raw, "zh-en/ascend/en")]["decode_language"] = "en"
    with pytest.raises(ValidationError, match="share a forced language"):
        SlicesConfig.model_validate(raw)


def test_repo_models_config_loads():
    config = load_models_config()
    assert config.decoding.num_beams == 1  # greedy, for every system
    assert config.variants["beam5"].num_beams == 5
    assert config.decoding_for(None) == config.decoding
    assert config.decoding_for("beam5") == config.variants["beam5"]
    assert config.model("mock").backend == "mock"
    with pytest.raises(KeyError, match="no model 'whisper-huge'"):
        config.model("whisper-huge")
    with pytest.raises(KeyError, match="no decoding variant 'beam9'"):
        config.decoding_for("beam9")


def test_qwen_has_a_language_name_for_every_decode_language():
    names = load_models_config().qwen3_asr.language_names
    forced = {spec.forced_language for spec in load_slices_config().slices}
    assert forced <= set(names)
    assert names["ja"] == "Japanese"
    assert names["zh"] == "Chinese"


def _models(**changes):
    raw = {
        "decoding": {"num_beams": 1, "max_new_tokens": 440},
        "qwen3_asr": {"worker": {"env": "qwen-asr", "expect": {}}, "language_names": {}},
        "models": {"mock": {"backend": "mock", "batch_size": 4}},
    }
    return ModelsConfig.model_validate({**raw, **changes})


def _pinned(**changes):
    spec = {
        "backend": "whisper_hf",
        "repo_id": "openai/whisper-tiny",
        "revision": "a" * 40,
        "license": "apache-2.0",
        "files": [{"path": "config.json", "size": 10, "digest": "git-sha1:" + "0" * 40}],
        "dtype": "float16",
        "batch_size": 8,
    }
    return {**spec, **changes}


def test_a_pinned_model_knows_its_download_size():
    config = _models(models={"whisper-tiny": _pinned()})
    assert config.model("whisper-tiny").download_bytes == 10
    assert config.model("whisper-tiny").attention == "sdpa"


@pytest.mark.parametrize(
    "changes",
    [
        {"models": {"Whisper Tiny": _pinned()}},  # the name goes into a run ID
        {"models": {"whisper-tiny": _pinned(revision="main")}},
        {"models": {"whisper-tiny": _pinned(files=[])}},
        {"models": {"whisper-tiny": _pinned(dtype="int8")}},
        {"models": {"whisper-tiny": _pinned(backend="whisper_cpp")}},
        {"models": {"whisper-tiny": _pinned(beam=5)}},
        {"variants": {"greedy": {"num_beams": 1, "max_new_tokens": 440}}},  # equals the default
        {"variants": {"beam-5": {"num_beams": 5, "max_new_tokens": 440}}},
        {"decoding": {"num_beams": 0, "max_new_tokens": 440}},
        {"decoding": {"num_beams": 1, "max_new_tokens": 440, "temperature": 0.2}},
    ],
)
def test_models_config_rejects_bad_values(changes):
    with pytest.raises(ValidationError):
        _models(**changes)


# --- The answers behind a frozen rule, and published numbers --------------------------------


def test_every_frozen_rule_is_the_rule_its_tally_gives():
    """A rule is frozen from what a person heard or read on dev, never from which variant
    gives the lower error rate (docs/METRICS.md). So `configs/metrics.yaml` holds the answers
    beside each rule, and a rule that the answers do not give fails here. A language with
    no tally was not judged: it has to be on the default."""
    from asr_eval.config import load_metrics_config
    from asr_eval.data.listen import (
        SPLIT_LANGUAGES,
        SaidTally,
        parentheses_rule,
        split_parentheses_rule,
    )
    from asr_eval.data.numbers_review import numbers_rule
    from asr_eval.normalize import NUMBER_STEPS

    metrics = load_metrics_config()
    by_script = metrics.tallies.parentheses_by_script
    assert set(metrics.tallies.parentheses) <= set(metrics.parentheses)
    assert set(by_script) <= set(metrics.parentheses) & SPLIT_LANGUAGES
    assert not set(metrics.tallies.parentheses) & SPLIT_LANGUAGES  # those have two columns
    assert set(metrics.tallies.numbers) <= set(metrics.numbers)
    for language, rule in metrics.parentheses.items():
        if language in by_script:
            # Judged by what the parentheses hold: each kind by the same rule, put together.
            kinds = by_script[language]
            cjk, latin = (SaidTally(**kind.model_dump()) for kind in (kinds.cjk, kinds.latin))
            assert rule == split_parentheses_rule(cjk, latin), language
            continue
        answers = metrics.tallies.parentheses.get(language)
        tally = SaidTally(**answers.model_dump()) if answers else SaidTally()
        assert rule == (parentheses_rule(tally) or "drop"), language
    for language, rule in metrics.numbers.items():
        answers = metrics.tallies.numbers.get(language)
        tally = SaidTally(**answers.model_dump()) if answers else SaidTally()
        expected = numbers_rule(tally) if language in NUMBER_STEPS else "as_written"
        assert rule == expected, language


def test_a_tally_holds_counts_and_nothing_else():
    from pydantic import ValidationError

    from asr_eval.config import Tallies, Tally

    assert Tally(yes=3, no=1).unclear == 0
    assert Tallies().parentheses == {} and Tallies().numbers == {}
    assert Tallies().parentheses_by_script == {}
    both = {"cjk": {"yes": 12, "no": 1}, "latin": {"yes": 1, "no": 14}}
    assert Tallies(parentheses_by_script={"zh": both}).parentheses_by_script["zh"].latin.no == 14
    with pytest.raises(ValidationError, match="in one column or by script, not both"):
        Tallies(parentheses={"zh": {"yes": 1, "no": 2}}, parentheses_by_script={"zh": both})
    with pytest.raises(ValidationError):
        Tally(yes=-1, no=0)
    with pytest.raises(ValidationError):
        Tally(yes=1, no=0, maybe=2)


def test_published_numbers_load_and_say_where_they_come_from():
    from pydantic import ValidationError

    from asr_eval.config import PublishedNumber, load_models_config, load_published_config
    from asr_eval.metrics.rates import metrics_for

    config = load_published_config()
    models = load_models_config().models
    slices = {spec.name: spec for spec in load_slices_config().slices}
    rules = load_metrics_config()
    for entry in config.published:
        assert entry.system in models, entry.system
        assert entry.slice in slices, entry.slice
        assert entry.url.startswith("https://")
        assert entry.decoding and entry.normalizer and entry.source
        # The row is one that today's rules give the slice. The sanity table leaves out an
        # entry whose row it does not find, so a rule that renames a row would otherwise
        # drop a published number from the table without a word.
        spec = slices[entry.slice]
        rows = metrics_for(
            spec.language,
            spec.metric,
            parentheses=rules.parentheses.get(spec.language, "drop"),
            numbers=rules.numbers.get(spec.language),
        )
        assert entry.row in {row.name for row in rows}, (entry.slice, entry.row)
    with pytest.raises(ValidationError):  # a number with no account of how it was scored
        PublishedNumber(system="whisper-small", slice="en/fleurs", row="wer", percent=9.0,
                        source="a paper", url="https://example.org")  # fmt: skip


def test_a_models_note_is_no_part_of_a_runs_identity():
    from asr_eval.config import load_models_config
    from asr_eval.runner import model_ref

    spec = load_models_config().model("qwen3-asr-0.6b")
    assert spec.note and "repetition fix" in spec.note
    silent = spec.model_copy(update={"note": None})
    assert model_ref("qwen3-asr-0.6b", spec) == model_ref("qwen3-asr-0.6b", silent)


def test_every_reported_slice_is_in_exactly_one_market():
    """The report's headings come from the config, so a market is added there and nowhere
    else. A reported slice outside every market, or in two, does not load."""
    config = load_slices_config()
    titles = [market.title for market in config.markets]
    assert titles[0] == "Japanese"  # the lead market
    assert len(titles) == len(set(titles))
    for spec in config.slices:
        if spec.role == "reported":
            assert config.market_of(spec.name) is not None, spec.name
    assert config.market_of("es/cv/mexico").title == "Spanish"
    assert config.market_of("pt-br/fleurs").title != config.market_of("pt-pt/smassive").title
    # Within a market the patterns give the order: Speech-MASSIVE leads Spanish, OpenSLR ends it.
    spanish = config.market_of("es/cv/mexico")
    order = sorted(
        ["es/slr/ar", "es-419/fleurs", "es/cv/mexico", "es-es/smassive"], key=spanish.position
    )
    assert order == ["es-es/smassive", "es/cv/mexico", "es-419/fleurs", "es/slr/ar"]
    raw = yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text())
    raw["markets"] = [market for market in raw["markets"] if market["title"] != "Korean"]
    with pytest.raises(ValidationError, match="ko/fleurs: a reported slice is in exactly one"):
        SlicesConfig.model_validate(raw)
    raw = yaml.safe_load((settings.CONFIGS_DIR / "slices.yaml").read_text())
    raw["markets"].append({"title": "Again", "slices": ["ja/*"]})
    with pytest.raises(ValidationError, match=r"is in \['Japanese', 'Again'\]"):
        SlicesConfig.model_validate(raw)
