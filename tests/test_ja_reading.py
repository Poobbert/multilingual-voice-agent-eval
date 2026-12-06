"""Kana to romaji (golden cases) and sentence readings from the dictionary."""

import pytest

from asr_eval.normalize.ja_reading import (
    Token,
    kana_to_romaji,
    romaji,
    spoken_kana,
    to_katakana,
    tokenize,
)


@pytest.mark.parametrize(
    ("kana", "expected"),
    [
        ("ピンク", "pinku"),
        ("オンガク", "ongaku"),
        ("おんがく", "ongaku"),  # hiragana reads the same
        ("シチジ", "shichiji"),  # shi, chi, ji
        ("ツヅク", "tsuzuku"),  # tsu, zu
        ("フジサン", "fujisan"),  # fu
        ("キョウ", "kyou"),  # a spelled-out long vowel stays as spelled
        ("トーキョー", "tōkyō"),  # ー lengthens the vowel before it
        ("ジュージ", "jūji"),
        ("コーヒー", "kōhī"),
        ("ガッコー", "gakkō"),  # ッ doubles the next consonant
        ("ザッシ", "zasshi"),
        ("イッパイ", "ippai"),
        ("マッチャ", "matcha"),  # ッ before ch is written t
        ("ニッポン", "nippon"),
        ("シンブン", "shinbun"),  # ン is always n
        ("コンニチワ", "konnichiwa"),
        ("コンヤ", "kon'ya"),  # n' before y
        ("カンイ", "kan'i"),  # n' before a vowel
        ("コニャ", "konya"),  # which keeps it apart from ニャ
        ("ファイル", "fairu"),  # loanword syllables
        ("ウィキ", "wiki"),
        ("ティー", "tī"),
        ("ジェット", "jetto"),
        ("ヴァイオリン", "vaiorin"),
    ],
)
def test_kana_to_romaji_golden(kana, expected):
    assert kana_to_romaji(kana) == expected


def test_kana_to_romaji_passes_other_text_through():
    assert kana_to_romaji("iPhone 7") == "iPhone 7"
    assert kana_to_romaji("7ジ") == "7ji"


def test_kana_to_romaji_edge_marks():
    assert kana_to_romaji("ー") == ""  # nothing to lengthen
    assert kana_to_romaji("アッ") == "a"  # a final ッ has nothing to double
    assert kana_to_romaji("") == ""


def test_to_katakana_only_changes_hiragana():
    assert to_katakana("ひらがなカタカナ漢字abc") == "ヒラガナカタカナ漢字abc"


def test_spoken_kana_keeps_ei_as_written_but_follows_other_long_vowels():
    sensei = Token("先生", kana="センセイ", pron="センセー", pos1="名詞", pos2="普通名詞")
    tokyo = Token("東京", kana="トウキョウ", pron="トーキョー", pos1="名詞", pos2="固有名詞")
    wo = Token("を", kana="ヲ", pron="オ", pos1="助詞", pos2="格助詞")
    assert spoken_kana(sensei) == "センセイ"
    assert spoken_kana(tokyo) == "トーキョー"
    assert spoken_kana(wo) == "オ"  # the particle is said "o"
    assert spoken_kana(Token("iPhone", None, None, "名詞", "普通名詞")) == "iPhone"
    assert spoken_kana(Token("語", kana="ゴ", pron=None, pos1="名詞", pos2="普通名詞")) == "ゴ"


def test_tokenize_gives_readings_where_the_dictionary_has_them():
    tokens = tokenize("東京の天気")
    assert [t.surface for t in tokens] == ["東京", "の", "天気"]
    assert tokens[0].kana == "トウキョウ"
    assert tokens[0].pron == "トーキョー"
    assert tokenize("7")[0].pron is None


# Readings as fugashi 1.5 with unidic-lite 1.0.8 gives them. They are machine-made:
# 明日 comes out as "asu", though "ashita" is the everyday reading.
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("窓を閉めて", "mado o shimete"),  # "close the window"
        ("ピアノを磨いて", "piano o migaite"),  # "polish the piano"
        ("東京の天気を教えてください", "tōkyō no tenki o oshiete kudasai"),
        ("食べました", "tabemashita"),  # verb endings join the verb
        ("同意します", "dōi shimasu"),  # "I agree"
        ("今夜は学校に行きません。", "kon'ya wa gakkō ni ikimasen."),  # は is "wa"
        ("先生の音声を録音する", "sensei no onsei o rokuon suru"),
        ("明日7時に起こして", "asu 7 ji ni okoshite"),  # digits have no reading
        ("お送りするリンク", "o-okuri suru rinku"),  # a prefix joins with a hyphen
        ("iPhoneのSafariで開いて", "iPhone no Safari de hiraite"),  # Latin text is kept
        ("まわって", "mawatte"),  # ッ at the end of a stem doubles the ending's consonant
        ("図書館に寄って", "toshokan ni yotte"),  # "stop by the library": ッ doubles the t
    ],
)
def test_romaji_reads_sentences(text, expected):
    assert romaji(text) == expected


def test_the_dictionary_reads_ashita_as_asu_a_known_limit_of_readings():
    # 明日 ("tomorrow") is said "ashita" in everyday speech, and the dictionary gives the
    # formal "asu". So a reference with 明日 and a transcript with あした, which mean and
    # sound the same to a listener, have different readings. Reading-level CER
    # counts that as an error; this test pins the behaviour so the limit stays visible.
    assert tokenize("明日")[0].kana == "アス"
    assert "".join(token.kana or token.surface for token in tokenize("あした")) == "アシタ"
    assert romaji("明日") == "asu"
    assert romaji("あした") == "ashita"
