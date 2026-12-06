"""The number steps: golden cases. Every sentence is invented.

The romaji in the comments of the Japanese cases is there for a reader who can't read
kanji. It is written out here, not taken from the dictionary; where a reading is uncertain
the comment says so.
"""

import pytest

from asr_eval.normalize import NUMBER_STEPS, NormOptions, normalize, numbers_applied
from asr_eval.normalize.numbers import numerals_to_digits, words_to_digits

STEP = NormOptions(numbers="normalized")
AS_WRITTEN = NormOptions(numbers="as_written")
NO_FOLD = NormOptions(numbers="normalized", script_fold=False)
NO_ACCENTS = NormOptions(numbers="normalized", fold_diacritics=True)

SPANISH = [
    ("Tengo veinticinco gatos.", "tengo 25 gatos"),
    ("Nació en dos mil diecinueve", "nació en 2019"),
    ("treinta y un globos", "31 globos"),
    ("mil novecientos noventa y nueve", "1999"),
    ("veintiún días", "21 días"),
    ("ciento una palomas", "101 palomas"),
    ("doscientas mil hormigas", "200000 hormigas"),
    ("un millón doscientos mil", "1200000"),
    ("dos mil millones", "2000000000"),  # two thousand million
    ("cien mil", "100000"),
    ("5 mil pasos", "5000 pasos"),  # digits before a scale word are multiplied by it
    ("el número uno", "el número 1"),
    # A lone `un` or `una` is an article more often than a number, and stays.
    ("Compré una silla y un farol", "compré una silla y un farol"),
    # Read one by one, the digits stay apart.
    ("Cuenta: uno, dos, tres.", "cuenta 1 2 3"),
    # `y` joins a tens word and a unit, and nothing else.
    ("veinte y treinta", "20 y 30"),
    ("a las siete y media", "a las 7 y media"),
    ("cero coma cinco", "0 coma 5"),
    ("cien dos", "100 2"),  # `cien` is exactly one hundred; 102 is `ciento dos`
    ("treinta uno", "30 1"),  # without its `y` it is two numbers
    ("trae 3 sillas", "trae 3 sillas"),
    ("dieciseis", "dieciseis"),  # misspelled without its accent: not a number word
]

FRENCH = [
    ("quatre-vingt-dix-sept ballons", "97 ballons"),
    ("vingt et un", "21"),
    ("soixante et onze", "71"),
    ("soixante-quinze", "75"),
    ("mille neuf cent quatre-vingt-dix-neuf", "1999"),
    ("deux mille vingt-quatre", "2024"),
    ("dix-neuf cent quatre-vingt", "1980"),  # nineteen hundred and eighty
    ("trois cents pages", "300 pages"),
    ("cent un cailloux", "101 cailloux"),
    ("quatre-vingts", "80"),
    ("un million deux cent mille", "1200000"),
    ("deux milliards", "2000000000"),
    ("12 millions", "12000000"),
    ("septante-deux", "72"),  # Belgium and Switzerland
    ("nonante", "90"),
    ("zéro faute", "0 faute"),
    # A lone `un` or `une` stays.
    ("un chat et une souris", "un chat et une souris"),
    ("l'un des deux", "l un des 2"),
    # `et` stands only before `un` and, after `soixante`, before `onze`.
    ("vingt et onze", "20 et 11"),
    ("dix, onze", "10 11"),
]

PORTUGUESE = [
    ("cento e vinte e três", "123"),
    ("dois mil e dezenove", "2019"),  # Brazil's spelling
    ("dois mil e dezanove", "2019"),  # Portugal's
    ("mil novecentos e noventa e nove", "1999"),
    ("vinte e uma velas", "21 velas"),
    ("dezesseis", "16"),
    ("dezasseis", "16"),
    ("três milhões", "3000000"),
    ("um milhão", "1000000"),
    ("cem mil", "100000"),
    ("mil e um", "1001"),
    ("quinhentas e duas", "502"),
    ("duzentos e cinquenta e seis mil", "256000"),
    ("zero", "0"),
    # A lone `um` or `uma` stays.
    ("um barco e uma rede", "um barco e uma rede"),
    # `e` joins the parts of one number, never two numbers of the same size.
    ("dois e três", "2 e 3"),
    ("vinte três", "20 3"),  # a unit after a tens word needs its `e`
]

JAPANESE = [
    ("二千二十四年", "2024年"),  # nisen nijūyo-nen
    ("七時に起こして", "7時に起こして"),  # shichi-ji ni okoshite
    ("三百六十五日", "365日"),  # sanbyaku rokujūgo-nichi
    ("二〇二四年", "2024年"),  # ni zero ni yon nen: digit by digit
    ("〇九〇", "090"),  # zero kyū zero: a leading zero stays
    ("十時", "10時"),  # jū-ji
    ("九十九", "99"),  # kyūjūkyū
    ("百五", "105"),  # hyaku go
    ("3千円", "3000円"),  # san-zen en
    ("10万円", "100000円"),  # jū-man en
    ("一億二千万人", "120000000人"),  # ichioku nisenman-nin
    ("第一回", "第1回"),  # dai ikkai
    ("三点五", "3.5"),  # san ten go
    ("3.5キロ", "3.5キロ"),  # the period between two digits stays
    # itten go oku en: a decimal is not multiplied by the unit after it
    ("一点五億円", "1.5億円"),
    ("1.5億円", "1.5億円"),
    ("7:30に", "7:30に"),  # and so does the colon
    # nijū san shi, "twenty-three or four": not one number, so two, each the longest
    ("二十三四", "234"),
    # Chiba: 千 in a place name is treated like any other 千, on both sides
    ("千葉", "1000葉"),
    ("猫が好きです", "猫が好きです"),  # neko ga suki desu: no numeral, no change
]

CHINESE = [
    ("三百六十五天", "365天"),
    ("一百零五", "105"),  # the zero only holds a place
    ("一千零五十", "1050"),
    ("两千三百", "2300"),  # liǎng for two
    ("十二", "12"),
    ("十万", "100000"),
    ("一千万", "10000000"),
    ("二〇二四年", "2024年"),
    ("三点五", "3.5"),
    ("3.5公斤", "3.5公斤"),
    ("三点五万", "3.5万"),  # a decimal is not multiplied by the unit after it
    ("3.5万", "3.5万"),
    ("三点五十分", "3.50分"),  # ten to four, written like a decimal, as `3点50分` is
    ("3点50分", "3.50分"),
    # The short form of speech: a digit after 百, 千 or 万 counts in the next unit down.
    ("一百五", "150"),
    ("三万五", "35000"),
    # 一 in an ordinary word is treated like any other 一, on both sides
    ("一起去", "1起去"),
    ("兩千", "2000"),  # Traditional, folded to Simplified first
    ("二十三四个", "234个"),
    # "two or three": 两 beside another numeral with no unit is not a digit of a number
    ("两三个人", "两三个人"),
    ("两个人", "2个人"),
]

GOLDEN = {"es": SPANISH, "fr": FRENCH, "pt": PORTUGUESE, "ja": JAPANESE, "zh": CHINESE}
CASES = [(language, raw, expected) for language, cases in GOLDEN.items() for raw, expected in cases]


@pytest.mark.parametrize(("language", "raw", "expected"), CASES)
def test_number_step_golden(language, raw, expected):
    assert normalize(raw, language, STEP) == expected
    assert normalize(expected, language, STEP) == expected  # doing it twice changes nothing


def test_every_language_with_a_step_of_ours_has_ten_golden_cases():
    assert set(GOLDEN) == NUMBER_STEPS - {"en"}
    assert all(len(cases) >= 10 for cases in GOLDEN.values())


@pytest.mark.parametrize(
    ("language", "words", "digits"),
    [
        ("es", "pon cinco sillas azules", "pon 5 sillas azules"),
        ("es", "son las ocho treinta y cinco", "son las 8:35"),
        ("es", "diecinueve mil quinientos", "19.500"),
        ("fr", "il a quatre-vingt-onze ans", "il a 91 ans"),
        ("pt", "faltam vinte e cinco minutos", "faltam 25 minutos"),
        ("ja", "七時に起こして", "7時に起こして"),  # shichi-ji ni okoshite
        ("ja", "三点五キロ", "3.5キロ"),  # san ten go kiro
        ("zh", "一共三百六十五天", "一共365天"),
    ],
)
def test_words_and_digits_meet_only_with_the_step(language, words, digits):
    assert normalize(words, language, STEP) == normalize(digits, language, STEP)
    assert normalize(words, language) != normalize(digits, language)


@pytest.mark.parametrize("language", sorted(GOLDEN))
def test_without_the_step_nothing_moves(language):
    """A rule that is not frozen, and one frozen as written, give the same text."""
    for raw, _ in GOLDEN[language]:
        assert normalize(raw, language) == normalize(raw, language, AS_WRITTEN)


def test_a_decimal_point_and_a_colon_are_kept_only_with_the_step():
    assert normalize("3.5キロ", "ja") == "35キロ" == normalize("35キロ", "ja")
    assert normalize("3.5キロ", "ja", STEP) != normalize("35キロ", "ja", STEP)
    assert normalize("7:30に", "ja", STEP) != normalize("730に", "ja", STEP)
    assert normalize("3.5公斤", "zh", STEP) != normalize("35公斤", "zh", STEP)
    # A grouped number is still joined first, and a full stop is still punctuation.
    assert normalize("12,300円です。", "ja", STEP) == "12300円です"


def test_chinese_numerals_in_either_script():
    assert normalize("三點五萬", "zh", NO_FOLD) == "3.5萬"  # 萬 after a decimal stays as it is
    assert normalize("兩萬五千", "zh", NO_FOLD) == "25000"
    assert normalize("兩萬五千", "zh", STEP) == "25000"
    assert normalize("三億", "zh", NO_FOLD) == "300000000"


def test_the_short_form_is_chinese_only():
    assert numerals_to_digits("一百五", "zh") == "150"
    assert numerals_to_digits("百五", "ja") == "105"
    assert numerals_to_digits("一百零五", "zh") == "105"  # not after a zero
    assert numerals_to_digits("二十五", "zh") == "25"  # and not after 十
    assert numerals_to_digits("两", "ja") == "两"  # liǎng is not a Japanese numeral
    # So a recognizer's `23` for "two or three" is still an error with the step.
    assert normalize("两三个人", "zh", STEP) != normalize("23个人", "zh", STEP)
    assert normalize("两千三百", "zh", STEP) == normalize("2300", "zh", STEP)


def test_spanish_without_accents_looks_its_number_words_up_without_theirs():
    assert normalize("dieciséis búhos", "es", NO_ACCENTS) == "16 buhos"
    assert normalize("dieciseis buhos", "es", NO_ACCENTS) == "16 buhos"
    assert normalize("un millón", "es", NO_ACCENTS) == normalize("un millon", "es", NO_ACCENTS)
    # With accents kept, the misspelling is still a word, and still an error.
    assert normalize("dieciseis búhos", "es", STEP) == "dieciseis búhos"


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # every scale word once, largest first
        (
            "es",
            "tres millones cuatrocientos cincuenta y seis mil setecientos ochenta y nueve",
            "3456789",
        ),
        (
            "fr",
            "trois millions quatre cent cinquante six mille sept cent quatre vingt neuf",
            "3456789",
        ),
        (
            "pt",
            "três milhões quatrocentos e cinquenta e seis mil setecentos e oitenta e nove",
            "3456789",
        ),
        # a scale word used twice starts a new number, and takes what it multiplies along
        ("es", "dos mil tres mil", "2000 3000"),
        ("es", "dos millones tres millones", "2000000 3000000"),
        ("fr", "deux mille trois mille", "2000 3000"),
        ("pt", "dois mil e vinte e dois mil e vinte e um", "2020 e 2021"),
        ("es", "treinta y dos mil tres mil", "32000 3000"),
        ("fr", "mille mille", "1000 1000"),  # nothing to take along
        ("es", "dos mil tres", "2003"),
        # two words for the same place start a new number
        ("es", "quince veinte", "15 20"),
        ("fr", "trente quarante", "30 40"),
        ("pt", "cento duzentos", "100 200"),
        # digits that no scale word follows are left alone, and so is a leading zero
        ("es", "5 gatos y 07 mil", "5 gatos y 07 1000"),
    ],
)
def test_words_to_digits_on_normalized_text(language, text, expected):
    assert words_to_digits(text, language) == expected


def test_every_number_word_table_agrees_with_counting():
    """Each language's words for 0 to 20 and for the tens, written out here in full."""
    counting = {
        "es": "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece"
        " catorce quince dieciséis diecisiete dieciocho diecinueve veinte",
        "pt": "zero X dois três quatro cinco seis sete oito nove dez onze doze treze"
        " catorze quinze dezesseis dezessete dezoito dezenove vinte",
        "fr": "zéro X deux trois quatre cinq six sept huit neuf dix onze douze treize"
        " quatorze quinze seize dix-sept dix-huit dix-neuf vingt",
    }
    tens = {
        "es": "treinta cuarenta cincuenta sesenta setenta ochenta noventa cien",
        "pt": "trinta quarenta cinquenta sessenta setenta oitenta noventa cem",
        "fr": "trente quarante cinquante soixante soixante-dix quatre-vingts quatre-vingt-dix cent",
    }
    for language, line in counting.items():
        for value, word in enumerate(line.split()):
            if word != "X":  # the lone "one" that stays a word
                assert normalize(word, language, STEP) == str(value), (language, word)
        for value, word in zip(range(30, 101, 10), tens[language].split(), strict=True):
            assert normalize(word, language, STEP) == str(value), (language, word)


def test_japanese_and_chinese_digits_agree_with_counting():
    for value, numeral in enumerate("〇一二三四五六七八九十"):
        assert numerals_to_digits(numeral, "ja") == str(value)
        assert numerals_to_digits(numeral, "zh") == str(value)
    assert numerals_to_digits("零", "ja") == "0"
    for numeral, value in (("百", 100), ("千", 1000), ("万", 10**4), ("億", 10**8)):
        assert numerals_to_digits(numeral, "ja") == str(value)


def test_a_language_without_a_number_step_is_refused_one():
    for language in ("ko", "zh-en", "tr", "vi", "xx"):
        with pytest.raises(ValueError, match="has no number step"):
            normalize("12", language, STEP)
        assert normalize("12", language, AS_WRITTEN) == normalize("12", language)


def test_what_is_applied_when_no_rule_is_given():
    assert numbers_applied("en") == "normalized"  # Whisper's step is the default
    assert all(numbers_applied(language) == "as_written" for language in ("es", "ja", "ko"))
    assert numbers_applied("es", STEP) == "normalized"
    assert numbers_applied("en", AS_WRITTEN) == "as_written"
    assert numbers_applied("ko", AS_WRITTEN) == "as_written"


def test_english_keeps_whispers_step_under_either_name():
    text = "twenty five kites"
    assert normalize(text, "en") == normalize(text, "en", STEP) == "25 kites"
    assert normalize(text, "en", AS_WRITTEN) == "twenty five kites"
