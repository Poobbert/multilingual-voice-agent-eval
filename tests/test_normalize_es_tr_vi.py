"""Spanish, Turkish and Vietnamese normalizers: golden cases."""

import unicodedata

import pytest
from hidden_characters import code_point, hidden_in, holds

from asr_eval.normalize import NormOptions, es, normalize, tr
from asr_eval.normalize.es import fold_diacritics, unwrap_tts_markup
from asr_eval.normalize.tr import turkish_lower

KEEP = NormOptions(parentheses="keep")
FOLD = NormOptions(fold_diacritics=True)

SPANISH = [
    ("¿Dónde duerme el búho?", "dónde duerme el búho"),
    ("¡Hola! ¿Cómo va todo?", "hola cómo va todo"),
    # Seen in the sources: a question that is never closed, and Venezuelan text-to-speech markup
    (
        "¿Quiere que llame a_letter todos sus amigos",
        "quiere que llame a todos sus amigos",
    ),
    ("¿A_letter qué hora?", "a qué hora"),
    ("He_es dicho que no", "he dicho que no"),
    ("en verano o_letter en invierno", "en verano o en invierno"),
    # Seen in the sources: a Chilean line with a literal backslash and quote
    ('Dijo \\"hola\\" y se fue', "dijo hola y se fue"),
    ("EE. UU. y Canadá", "ee uu y canadá"),
    ("12 300 km2", "12300 km2"),
    ("«Hola», dijo.", "hola dijo"),
    ("pingüino", "pingüino"),
    ("Lima → Cusco", "lima cusco"),  # an arrow is a symbol
    ("una película 3D", "una película 3d"),
    (holds("an\u0303o", "U+0303"), "año"),  # n plus a combining tilde is composed
]


@pytest.mark.parametrize(("raw", "expected"), SPANISH)
def test_spanish_golden(raw, expected):
    assert normalize(raw, "es") == expected
    assert normalize(expected, "es") == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("pingüino", "pinguino"),
        ("El niño está aquí", "el niño esta aqui"),  # the letter ñ stays
        ("año", "año"),
        (holds("an\u0303o", "U+0303"), "año"),
        ("¿QUÉ DÍA ES?", "que dia es"),
        ("canción", "cancion"),
    ],
)
def test_spanish_without_diacritics(raw, expected):
    assert normalize(raw, "es", FOLD) == expected


def test_fold_diacritics_keeps_only_the_tilde_of_n():
    assert fold_diacritics("Ñ ñ") == "Ñ ñ"
    assert fold_diacritics("ã õ") == "a o"  # a tilde on another letter is an accent
    assert fold_diacritics("áéíóúü") == "aeiouu"
    assert fold_diacritics("") == ""


def test_spanish_parentheses():
    raw = "La Asociación de Lima (ADL) Inc., se reunirá"
    assert normalize(raw, "es") == "la asociación de lima inc se reunirá"
    assert normalize(raw, "es", KEEP) == "la asociación de lima adl inc se reunirá"


def test_tts_markup_is_only_unwrapped_at_the_end_of_a_word():
    assert unwrap_tts_markup("a_letter b") == "a b"
    assert unwrap_tts_markup("He_es") == "He"
    assert unwrap_tts_markup("a_letters") == "a_letters"
    assert unwrap_tts_markup("esto_es_una") == "esto_es_una"
    assert unwrap_tts_markup("_letter") == "_letter"  # markup needs a word before it


def test_tts_markup_is_a_spanish_rule():
    assert normalize("a_letter", "es") == "a"
    assert normalize("a_letter", "fr") == "a letter"


# --- Turkish ---------------------------------------------------------------------------------

TURKISH = [
    ("IĞDIR", "ığdır"),  # dotless capital I lowers to dotless ı
    ("İstanbul", "istanbul"),  # dotted capital İ lowers to plain i
    ("ISI", "ısı"),
    ("DİYARBAKIR", "diyarbakır"),
    # what str.lower() makes of İ elsewhere: i and a combining dot
    (holds("i\u0307stanbul", "U+0307"), "istanbul"),
    ("Işık ılık süt iç.", "ışık ılık süt iç"),
    (
        "Türkiye'nin başkenti Ankara'dır.",
        "türkiye nin başkenti ankara dır",
    ),
    ("KIZ", "kız"),
    ("kiz", "kiz"),
    ("Çok güzel!", "çok güzel"),
    ("19.500 kişi", "19500 kişi"),
    ("İİ II", "ii ıı"),
]


@pytest.mark.parametrize(("raw", "expected"), TURKISH)
def test_turkish_golden(raw, expected):
    assert normalize(raw, "tr") == expected
    assert normalize(expected, "tr") == expected


def test_python_lowercasing_gets_both_turkish_capitals_wrong():
    """The reason the Turkish normalizer exists."""
    assert "I".lower() == "i"
    assert [code_point(ch) for ch in "İ".lower()] == ["U+0069", "U+0307"]
    assert turkish_lower("I") == "ı"
    assert turkish_lower("İ") == "i"
    assert normalize("KIZ", "tr") != normalize("KIZ", "fr")


def test_the_turkish_cases_hold_the_four_letters_they_are_about():
    """Dotted and dotless i look alike in many fonts; the golden cases depend on which is
    which. Capital dotted İ is U+0130 and small dotless ı is U+0131."""
    assert [code_point(ch) for ch in "İIıi"] == ["U+0130", "U+0049", "U+0131", "U+0069"]
    assert [code_point(ch) for ch in "IĞDIR"] == ["U+0049", "U+011E", "U+0044", "U+0049", "U+0052"]
    assert [code_point(ch) for ch in normalize("IĞDIR", "tr")] == [
        "U+0131",
        "U+011F",
        "U+0064",
        "U+0131",
        "U+0072",
    ]
    assert [code_point(ch) for ch in normalize("İstanbul", "tr")[:1]] == ["U+0069"]
    assert hidden_in(normalize("İstanbul", "tr")) == []  # no combining dot is left behind


def test_the_combining_marks_in_the_source_are_the_ones_meant():
    """es.py and tr.py write a combining tilde and a combining dot as escapes."""
    assert code_point(es._TILDE) == "U+0303"
    assert code_point(tr._COMBINING_DOT) == "U+0307"


def test_a_capital_i_in_a_foreign_word_is_a_known_limit():
    """Turkish lowercasing turns every capital I into a
    dotless one. That is right for IĞDIR and wrong for a foreign name: `Instagram` becomes
    `ınstagram` and no longer matches a reference that writes `instagram`. Nothing in the
    text says which words are foreign, so this stays a stated limit (docs/METRICS.md)."""
    assert normalize("Instagram'ı aç", "tr") == "ınstagram ı aç"
    assert normalize("instagram'ı aç", "tr") == "instagram ı aç"
    assert normalize("WIFI", "tr") == "wıfı" != normalize("wifi", "tr")


def test_turkish_parentheses():
    assert normalize("(örnek) deneme", "tr") == "deneme"
    assert normalize("(örnek) deneme", "tr", KEEP) == "örnek deneme"


# --- Vietnamese ------------------------------------------------------------------------------

VIETNAMESE = [
    ("Việt Nam", "việt nam"),
    (holds("Vie\u0323\u0302t Nam", "U+0323", "U+0302"), "việt nam"),  # e, dot below, circumflex
    (holds("Vie\u0302\u0323t Nam", "U+0302", "U+0323"), "việt nam"),  # the marks the other way
    ("Tôi không biết.", "tôi không biết"),
    ("Đà Nẵng", "đà nẵng"),
    (
        "Xin chào, bạn khỏe không?",
        "xin chào bạn khỏe không",
    ),
    ("19.500 người", "19500 người"),
    ('"Phở" ngon!', "phở ngon"),
    (holds("a\u0301", "U+0301"), "á"),
    ("ƯỚC MƠ", "ước mơ"),
    (holds("o\u031b\u0301", "U+031B", "U+0301"), "ớ"),  # o, horn, acute
]


@pytest.mark.parametrize(("raw", "expected"), VIETNAMESE)
def test_vietnamese_golden(raw, expected):
    assert normalize(raw, "vi") == expected
    assert normalize(expected, "vi") == expected


def test_stacked_tone_marks_compare_equal_however_they_are_encoded():
    composed = "Việt"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    assert hidden_in(composed) == []
    assert hidden_in(decomposed) == ["U+0323", "U+0302"]  # dot below, then circumflex
    assert normalize(composed, "vi") == normalize(decomposed, "vi")


def test_tone_mark_placement_is_a_known_limit():
    """`hoà` (old style) and `hòa` (new style) are the same word with the mark on a
    different vowel. No Unicode form makes them equal, so they score as different
    (docs/METRICS.md)."""
    assert normalize("hoà", "vi") != normalize("hòa", "vi")


def test_vietnamese_parentheses():
    assert normalize("(ví dụ) thử", "vi") == "thử"
    assert normalize("(ví dụ) thử", "vi", KEEP) == "ví dụ thử"
