"""The shared normalization steps, with French and Portuguese, which use nothing else.

Golden cases: every expected value follows from the rules in
`asr_eval/normalize/base.py`, not copied from the code's output.
"""

from importlib import metadata

import pytest
from hidden_characters import code_point, holds

from asr_eval.normalize import NORM_PINS, NORM_VERSION, NORMALIZERS, NormOptions, base, normalize
from asr_eval.normalize.base import (
    drop_parenthesized,
    join_digit_groups,
    nfkc,
    strip_punctuation,
    strip_tags,
)

KEEP = NormOptions(parentheses="keep")

FRENCH = [
    # the curly and the straight apostrophe are one mark; elision splits into two words
    (holds("L\u2019homme, aujourd'hui…", "U+2019"), "l homme aujourd hui"),
    ("Est-ce que c'est vrai ?", "est ce que c est vrai"),
    # FLEURS groups digits with a no-break space or a thin space
    (holds("250\u00a0000 habitants", "U+00A0"), "250000 habitants"),
    (holds("12\u2009300 km²", "U+2009"), "12300 km2"),
    ("« bien sûr »", "bien sûr"),
    (holds("7\u00a0% des cas", "U+00A0"), "7 des cas"),
    ("Élève, où es-tu ?", "élève où es tu"),  # diacritics stay
    ("le 7e jour", "le 7e jour"),
    ("un cœur", "un cœur"),  # the ligature is a letter
    (holds("cafe\u0301", "U+0301"), "café"),  # a letter plus a combining accent is composed
    ("3,5 millions", "3 5 millions"),  # a decimal comma is not a digit group
    ("1.234,56 euros", "1234 56 euros"),
    ("Ils ont dit : « Non ! »", "ils ont dit non"),
]

PORTUGUESE = [
    ("2.300 pessoas", "2300 pessoas"),
    ("Disse-me que não.", "disse me que não"),
    ("400.000", "400000"),
    ("3.250m de altura", "3250m de altura"),
    ("o 1.000º dia", "o 1000o dia"),  # NFKC writes the ordinal mark as a letter
    ("a 7ª vez", "a 7a vez"),
    ("8% dos casos", "8 dos casos"),
    ('"Olá", disse ela.', "olá disse ela"),
    ("São Paulo, SP", "são paulo sp"),
    ("pôr-do-sol", "pôr do sol"),
    ("a  b\tc\n", "a b c"),
    ("Segunda-feira; em 2019.", "segunda feira em 2019"),
]


@pytest.mark.parametrize(("raw", "expected"), FRENCH)
def test_french_golden(raw, expected):
    assert normalize(raw, "fr") == expected


@pytest.mark.parametrize(("raw", "expected"), PORTUGUESE)
def test_portuguese_golden(raw, expected):
    assert normalize(raw, "pt") == expected


@pytest.mark.parametrize(
    ("raw", "dropped", "kept"),
    [
        ("« très bien » (TB) alors", "très bien alors", "très bien tb alors"),
        ("(Martin et al., 2001).", "", "martin et al 2001"),
        ("pão (especialmente de milho), e queijo", "pão e queijo", None),
        ("a (b (c) d) e", "a e", "a b c d e"),  # nested: the innermost goes first
        ("a (b c", "a b c", "a b c"),  # unclosed: only the mark goes
        # full-width parentheses are parentheses
        (holds("a \uff08b\uff09 c", "U+FF08", "U+FF09"), "a c", "a b c"),
        ("a () b", "a b", "a b"),
    ],
)
def test_parentheses_drop_or_keep_the_words(raw, dropped, kept):
    assert normalize(raw, "fr") == dropped
    if kept is not None:
        assert normalize(raw, "fr", KEEP) == kept


def test_parentheses_keep_is_the_only_difference_between_the_variants():
    assert normalize("pão (de milho) e queijo", "pt", KEEP) == "pão de milho e queijo"
    assert normalize("pão de milho e queijo", "pt", KEEP) == normalize(
        "pão de milho e queijo", "pt"
    )


# --- digit groups --------------------------------------------------------------------------

SEPARATORS = {
    "space": " ",
    "no-break space": holds("\u00a0", "U+00A0"),
    "thin space": holds("\u2009", "U+2009"),
    "narrow no-break space": holds("\u202f", "U+202F"),
    "period": ".",
    "comma": ",",
}
WORD_LANGUAGES = ["es", "fr", "pt", "tr", "vi", "nb"]


@pytest.mark.parametrize("language", WORD_LANGUAGES)
@pytest.mark.parametrize("separator", SEPARATORS.values(), ids=SEPARATORS.keys())
def test_every_separator_style_joins_in_every_non_english_language(language, separator):
    """A recognizer may write `19.500` where the reference has `19 500`."""
    assert normalize(f"x 19{separator}500 y", language) == "x 19500 y"
    assert normalize(f"1{separator}000{separator}000", language) == "1000000"


@pytest.mark.parametrize("language", WORD_LANGUAGES)
def test_a_four_digit_leading_group_is_not_joined(language):
    """`2019 500` is a year and a count, not one number."""
    assert normalize("2019 500", language) == "2019 500"
    assert normalize("en 2019 500 personas", language) == "en 2019 500 personas"
    assert normalize("2019, 500", language) == "2019 500"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("19 500", "19500"),
        ("7 000 000", "7000000"),
        ("400,000 people", "400000 people"),
        ("1 000th", "1000th"),
        ("2019 500", "2019 500"),  # the leading group has four digits
        ("12345 678", "12345 678"),
        ("19 50", "19 50"),  # the second group has two digits
        ("19 5000", "19 5000"),  # and here four
        ("12.30", "12.30"),  # a time or a decimal
        ("3,5", "3,5"),
        ("0,500", "0,500"),  # a leading 0 is not a thousands group
        ("1.234,56", "1234,56"),  # the decimal part stays
        ("1.000 000", "1000 000"),  # one separator per number: only the first pair joins
        ("100 200 300", "100200300"),  # the known cost: three numbers read as one
        ("3,141", "3141"),  # and a three-place decimal reads as a group
        ("a1 000", "a1000"),
        ("", ""),
    ],
)
def test_join_digit_groups_golden(raw, expected):
    assert join_digit_groups(raw) == expected


# --- the single steps -----------------------------------------------------------------------


def test_nfkc_folds_width_and_composes():
    wide = holds(
        "\uff21\uff22\uff23\u3000\uff11\uff12\uff13",
        *("U+FF21", "U+FF22", "U+FF23", "U+3000", "U+FF11", "U+FF12", "U+FF13"),
    )
    assert nfkc(wide) == "ABC 123"  # full-width forms, and the ideographic space
    half_width_ga = "\uff76\uff9e"  # half-width katakana ka and its voicing mark
    assert [code_point(ch) for ch in half_width_ga] == ["U+FF76", "U+FF9E"]
    assert nfkc(half_width_ga) == "ガ"
    assert [code_point(ch) for ch in nfkc(half_width_ga)] == ["U+30AC"]  # one composed kana
    assert nfkc("km²") == "km2"
    assert nfkc(holds("e\u0301", "U+0301")) == "é"
    assert [code_point(ch) for ch in nfkc("e" + chr(0x0301))] == ["U+00E9"]  # one composed letter


def test_nfkc_drops_invisible_format_characters():
    assert nfkc(holds("a\u200bb", "U+200B")) == "ab"  # zero-width space
    assert nfkc(holds("co\u00adop", "U+00AD")) == "coop"  # soft hyphen
    assert nfkc(holds("\ufeffabc", "U+FEFF")) == "abc"  # byte-order mark
    assert nfkc(holds("a\u200eb\u200fc", "U+200E", "U+200F")) == "abc"  # direction marks


@pytest.mark.parametrize(
    ("point", "name"),
    [
        (0x0027, "apostrophe"),
        (0x2019, "right single quotation mark"),
        (0x2018, "left single quotation mark"),
        (0x02BC, "modifier letter apostrophe"),
        (0x02BB, "modifier letter turned comma"),
        (0x00B4, "acute accent"),
        (0x0060, "grave accent"),
        (0xFF07, "full-width apostrophe"),
    ],
)
def test_apostrophe_look_alikes_are_one_mark(point, name):
    mark = chr(point)
    assert nfkc(f"l{mark}ami") == "l'ami", name
    assert normalize(f"l{mark}ami", "fr") == "l ami", name


def test_the_apostrophe_table_holds_the_code_points_it_was_written_with():
    """The table in base.py is written with escapes; this pins what they are."""
    table = base._APOSTROPHES
    assert sorted(code_point(chr(key)) for key in table) == [
        "U+0060",
        "U+00B4",
        "U+02BB",
        "U+02BC",
        "U+2018",
        "U+2019",
    ]
    assert set(table.values()) == {"'"}


def test_tags_go_with_their_content():
    assert strip_tags("[UNK] hello <noise> world").split() == ["hello", "world"]
    assert normalize("[UNK] bonjour <bruit> monde", "fr") == "bonjour monde"
    assert normalize("bon[UNK]jour", "fr") == "bon jour"  # a tag never glues two words
    assert normalize("「titre」 «mot»", "fr") == "titre mot"  # quotes are not tags


def test_drop_parenthesized_leaves_other_text_alone():
    assert drop_parenthesized("a (b) c (d) e").split() == ["a", "c", "e"]
    assert drop_parenthesized("no parentheses") == "no parentheses"


def test_punctuation_and_symbols_become_spaces_and_marks_stay():
    assert strip_punctuation("a,b.c!d") == "a b c d"
    assert strip_punctuation("5 + 5 = 10 €") == "5   5   10  "
    assert strip_punctuation("a_b") == "a b"  # the underscore is punctuation
    assert strip_punctuation("é ー 々") == "é ー 々"  # letters and marks


def test_a_language_without_a_normalizer_gets_the_base_steps():
    assert "nb" not in NORMALIZERS
    assert normalize("Hva heter du?", "nb") == "hva heter du"
    assert normalize("(Oslo) 19 500 kr.", "nb") == "19500 kr"


@pytest.mark.parametrize(("raw", "expected"), FRENCH + PORTUGUESE)
def test_normalizing_twice_changes_nothing(raw, expected):
    assert normalize(expected, "fr") == expected


def test_empty_and_blank_text():
    assert normalize("", "fr") == ""
    assert normalize(" \t\n", "fr") == ""
    assert normalize("?!...", "fr") == ""


# --- options and versions -------------------------------------------------------------------


def test_options_label():
    assert NormOptions().label() == "default"
    assert KEEP.label() == "parentheses=keep"
    assert (
        NormOptions(parentheses="keep", fold_diacritics=True).label()
        == "parentheses=keep,fold_diacritics=True"
    )
    assert NormOptions(script_fold=False, numbers="as_written").label() == (
        "script_fold=False,numbers=as_written"
    )


def test_norm_version_is_a_string_for_score_files():
    assert isinstance(NORM_VERSION, str) and NORM_VERSION


@pytest.mark.parametrize("package", sorted(NORM_PINS))
def test_packages_that_decide_normalized_text_are_pinned(package):
    """Upgrading one of these can change scores. Re-check the golden cases, bump
    NORM_VERSION and update NORM_PINS in the same commit."""
    assert metadata.version(package) == NORM_PINS[package]


@pytest.mark.parametrize("language", ["fr", "es", "pt", "vi", "nb", "ja", "zh", "ko", "zh-en"])
def test_a_dotted_capital_i_lowers_to_a_plain_i_in_every_language(language):
    """Plain `str.lower()` writes U+0130 as i plus a combining
    dot, so `İstanbul` would differ from `istanbul` and keep a mark that counts as a character."""
    assert code_point("İ") == "U+0130"
    assert [code_point(ch) for ch in "İ".lower()] == ["U+0069", "U+0307"]
    assert base.lowercase("İstanbul") == "istanbul"
    assert normalize("İstanbul", language) == normalize("istanbul", language) == "istanbul"
    assert [code_point(ch) for ch in normalize("İ", language)] == ["U+0069"]


def test_known_costs_of_the_base_steps():
    """What docs/METRICS.md lists as the price of each rule, pinned so that it stays a
    stated cost and not a surprise. Each of these hides or invents a difference."""
    # a spoken symbol is lost: "8%" and "8" are the same after normalization
    assert normalize("el 8% de la gente", "es") == normalize("el 8 de la gente", "es")
    # `<...>` is a tag, so words between a stray < and > go with it
    assert normalize("x < y pero z > w", "es") == "x w"
    # digit groups: a number read in groups and written two ways no longer matches
    assert normalize("llama al 555 123 456", "es") == "llama al 555123456"
    assert normalize("llama al 555-123-456", "es") == "llama al 555 123 456"
    assert normalize("los números 100 200 300", "es") != normalize(
        "los números 100, 200, 300", "es"
    )
