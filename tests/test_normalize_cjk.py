"""Japanese, Chinese, Korean and mixed zh-en normalizers: golden cases.

The romaji in the comments of the Japanese cases is there for a reader who can't read
kanji. Where it comes from the dictionary it is machine-made, and sometimes wrong for
names and numbers.
"""

import unicodedata

import pytest
from hidden_characters import code_point, holds

from asr_eval.normalize import NormOptions, normalize
from asr_eval.normalize.ja_reading import reading
from asr_eval.normalize.zh import to_simplified

KEEP = NormOptions(parentheses="keep")
NO_FOLD = NormOptions(script_fold=False)

JAPANESE = [
    # watashi wa JR ni noru: quotes, comma and full stop go; full-width JR is lowercased
    (holds("「私は、\uff2a\uff32に乗る。」", "U+FF2A", "U+FF32"), "私はjrに乗る"),
    # jan pōru san: the double hyphen inside a foreign name is a symbol
    ("ジャン＝ポールさん", "ジャンポールさん"),
    # itte kimasu, drawn out with a wave: the wave goes
    ("行ってきま～す", "行ってきます"),
    # neko ga san-biki imasu: a full-width digit becomes ASCII
    (holds("猫が\uff13匹います", "U+FF13"), "猫が3匹います"),
    # half-width katakana becomes full-width, and the voicing mark joins its letter
    ("ﾊﾝｶｸ ｶﾞｷﾞｸﾞ", "ハンカクガギグ"),
    # tōkyō ōsaka: an ideographic space is a space, and spaces go
    (holds("東京\u3000大阪", "U+3000"), "東京大阪"),
    ("広さは12,300 km²です", "広さは12300km2です"),
    # pītā pākā: the middle dot goes, the long-vowel mark stays
    ("ピーター・パーカー", "ピーターパーカー"),
    # hitobito: the repeat mark is a letter
    ("人々", "人々"),
    # iPhone o katta
    ("iPhoneを買った！", "iphoneを買った"),
    # kujira wa, amimono ga tokui desu. ("The whale is good at knitting.")
    ("鯨は、編み物が得意です。", "鯨は編み物が得意です"),
    # jū-ji kara jūni-ji: the wave dash between two times goes
    ("10時〜12時", "10時12時"),
    ("値段の30%は", "値段の30は"),
    ("…そうですか？", "そうですか"),
]


def test_the_half_width_katakana_case_is_half_width():
    """The case reads the same in full-width, so its code points are pinned: every kana
    and voicing mark of the input is in the half-width block, and none of the output is."""
    raw, expected = next(case for case in JAPANESE if case[1] == "ハンカクガギグ")
    assert all(0xFF61 <= ord(ch) <= 0xFF9F for ch in raw if ch != " ")
    assert [code_point(ch) for ch in raw if ch != " "][-6:] == [
        "U+FF76",
        "U+FF9E",
        "U+FF77",
        "U+FF9E",
        "U+FF78",
        "U+FF9E",
    ]
    assert all(0x30A0 <= ord(ch) <= 0x30FF for ch in expected)
    assert [code_point(ch) for ch in expected[-3:]] == ["U+30AC", "U+30AE", "U+30B0"]


@pytest.mark.parametrize(("raw", "expected"), JAPANESE)
def test_japanese_golden(raw, expected):
    assert normalize(raw, "ja") == expected
    assert normalize(expected, "ja") == expected


@pytest.mark.parametrize(
    ("raw", "dropped", "kept"),
    [
        # kokusai rengō (United Nations) no honbu
        (
            "国際連合（United Nations）の本部",
            "国際連合の本部",
            "国際連合unitednationsの本部",
        ),
        # a reading gloss: bara no hana, with (bara) after the kanji
        ("薔薇（ばら）の花", "薔薇の花", "薔薇ばらの花"),
        # a stage direction before the sentence: (nemusō ni) kame ga haiku o yomimasu
        (
            "（眠そうに）亀が俳句を詠みます。",
            "亀が俳句を詠みます",
            "眠そうに亀が俳句を詠みます",
        ),
        # ASCII parentheses are treated the same
        ("図書館(LIB)は", "図書館は", "図書館libは"),
    ],
)
def test_japanese_parentheses(raw, dropped, kept):
    assert normalize(raw, "ja") == dropped
    assert normalize(raw, "ja", KEEP) == kept


# Chinese: a rule can keep one kind of parentheses and drop the other, by whether the
# parentheses hold a Chinese character. Invented sentences.
@pytest.mark.parametrize(
    ("raw", "drop", "keep", "keep_cjk", "keep_latin"),
    [
        # a phrase in Chinese characters, read aloud
        (
            "今天下雨（雨下得很大）。",
            "今天下雨",
            "今天下雨雨下得很大",
            "今天下雨雨下得很大",
            "今天下雨",
        ),
        # a gloss in Latin script, skipped
        ("他喜欢喝茶（Tea）。", "他喜欢喝茶", "他喜欢喝茶tea", "他喜欢喝茶", "他喜欢喝茶tea"),
        # both in one sentence: neither of the two old rules fits it
        (
            "小猫（Kitty）在睡觉（睡得很香）",
            "小猫在睡觉",
            "小猫kitty在睡觉睡得很香",
            "小猫在睡觉睡得很香",
            "小猫kitty在睡觉",
        ),
        # a Chinese phrase with a foreign name inside it counts as Chinese
        (
            "我们去公园（在 Riverside 旁边）",
            "我们去公园",
            "我们去公园在riverside旁边",
            "我们去公园在riverside旁边",
            "我们去公园",
        ),
        # a gloss inside a phrase: the inner part is judged first, then the outer one
        (
            "这座桥（又叫彩虹桥（Rainbow Bridge））很长",
            "这座桥很长",
            "这座桥又叫彩虹桥rainbowbridge很长",
            "这座桥又叫彩虹桥很长",
            "这座桥很长",
        ),
        # ASCII marks, and digits alone, which hold no Chinese character
        ("成立于那一年(1998)的公司", "成立于那一年的公司", "成立于那一年1998的公司",
         "成立于那一年的公司", "成立于那一年1998的公司"),
        ("没有括号的句子", "没有括号的句子", "没有括号的句子", "没有括号的句子", "没有括号的句子"),
    ],
)  # fmt: skip
def test_chinese_parentheses_by_what_they_hold(raw, drop, keep, keep_cjk, keep_latin):
    rules = {"drop": drop, "keep": keep, "keep_cjk": keep_cjk, "keep_latin": keep_latin}
    for rule, expected in rules.items():
        assert normalize(raw, "zh", NormOptions(parentheses=rule)) == expected, rule


def test_an_inner_part_that_is_kept_does_not_save_an_outer_part_that_is_dropped():
    """The outer phrase is Chinese and the gloss inside it is Latin. Keeping only Latin
    drops the outer phrase, and the gloss goes with it: it was part of what was dropped."""
    raw = "这座桥（又叫彩虹桥（Rainbow Bridge））很长"
    assert normalize(raw, "zh", NormOptions(parentheses="keep_latin")) == "这座桥很长"


def test_the_two_mixed_rules_work_in_any_language_and_english_goes_through_whisper():
    assert normalize(
        "la capital (首都) es Lima (LIM)", "es", NormOptions(parentheses="keep_cjk")
    ) == ("la capital 首都 es lima")
    assert normalize(
        "the capital (首都) is Lima (LIM)", "en", NormOptions(parentheses="keep_latin")
    ) == ("the capital is lima lim")


# --- Japanese readings (machine-made, from the dictionary) -----------------------------------


@pytest.mark.parametrize(
    ("spellings", "expected"),
    [
        (["子供", "子ども", "こども"], "コドモ"),  # kodomo, "child": kanji, mixed, kana
        (["東京", "とうきょう"], "トーキョー"),  # tōkyō
        (["行なう", "行う"], "オコナウ"),  # okonau: two ways to write the ending
        (["頑張ります", "がんばります"], "ガンバリマス"),  # ganbarimasu
        (["人々"], "ヒトビト"),  # hitobito
    ],
)
def test_spellings_of_one_word_share_a_reading(spellings, expected):
    """What reading-level CER is for: kanji and kana spellings differ on the surface only."""
    assert {reading(normalize(text, "ja")) for text in spellings} == {expected}
    assert len({normalize(text, "ja") for text in spellings}) == len(spellings)


def test_reading_of_a_sentence():
    # watakushi wa JR ni noru: the particle は reads wa; Latin letters have no reading
    sentence = holds("「私は、\uff2a\uff32に乗る。」", "U+FF2A", "U+FF32")
    assert reading(normalize(sentence, "ja")) == "ワタクシワjrニノル"
    # kujira wa amimono ga tokui desu
    assert reading("鯨は編み物が得意です") == "クジラワアミモノガトクイデス"
    assert reading("") == ""


def test_reading_known_limit_ashita():
    """明日 ("tomorrow") is read asu by the dictionary, and people mostly say ashita. A
    transcript that writes あした is right, and does not match at the reading level
    (docs/METRICS.md)."""
    assert reading("明日") == "アス"
    assert reading("あした") == "アシタ"


def test_reading_known_limits_formal_readings_and_digits():
    """More places where the dictionary's one reading is not what was said, or where the
    reading level cannot help. Each is listed in docs/METRICS.md."""
    assert reading("私") == "ワタクシ"  # watakushi; people mostly say watashi
    assert reading("わたし") == "ワタシ"
    assert reading("日本") == "ニッポン"  # nippon; nihon is at least as common
    assert reading("にほん") == "ニホン"
    # a digit has no reading, so digits against kanji numerals still differ: jū-ji, "ten o'clock"
    assert reading("10時") == "10ジ"
    assert reading("十時") == "ジュージ"
    # and a digit changes how the next word is read: tsuitachi or ichinichi, read as "1 ka"
    assert reading("1日") == "1カ"
    assert reading("一日") == "イチニチ"
    # a loanword with and without its final long vowel stays two spellings: konpyūtā
    assert reading("コンピューター") != reading("コンピュータ")


def test_the_reading_is_taken_from_the_normalized_surface_not_the_raw_text():
    """The dictionary splits words at a space. 東 京都 reads higashi kyōto ("east Kyoto")
    as typed, and tōkyō-to ("Tokyo metropolis") once the space is gone. Reading-level CER
    normalizes first, so a stray space cannot change a reading. Readings are machine-made."""
    assert normalize("東 京都", "ja") == normalize("東京都", "ja") == "東京都"
    assert reading("東 京都") == "ヒガシキョート"
    assert reading(normalize("東 京都", "ja")) == reading("東京都") == "トーキョート"


def test_reading_of_a_loanword_keeps_its_spelling():
    """The tenth example of docs/METRICS.md: konpyūtā with and without its last long
    vowel are two spellings, and both read as written."""
    assert reading("コンピューター") == "コンピューター"
    assert reading("コンピュータ") == "コンピュータ"


def test_a_decimal_point_between_digits_is_lost_in_character_scored_languages():
    """A known limit (docs/METRICS.md). The point becomes a space and spaces are then
    removed, so 3.5 and 35 are the same string: 3.5 kiro hashitta against 35 kiro hashitta.
    In a language scored by words the two stay different."""
    assert normalize("3.5キロ走った", "ja") == normalize("35キロ走った", "ja") == "35キロ走った"
    assert normalize("3.5公里", "zh") == normalize("35公里", "zh")
    assert normalize("1.5배", "ko") == normalize("15배", "ko")
    assert normalize("1:30に起きる", "ja") == normalize("130に起きる", "ja")
    assert normalize("3.5 km", "es") == "3 5 km" != normalize("35 km", "es")


# --- Chinese ---------------------------------------------------------------------------------

CHINESE = [
    ("軟體", "软体"),  # characters only: not 软件, the mainland's word
    ("這個，那個。", "这个那个"),
    ("安娜·玛丽亚", "安娜玛丽亚"),  # the dot inside a foreign name goes
    ("《红楼梦》；", "红楼梦"),
    ("臺灣 台灣", "台湾台湾"),
    ("8%。", "8"),
    ("1,400 人", "1400人"),
    ("“苹果”和“香蕉”", "苹果和香蕉"),
    ("頭髮 發現", "头发发现"),  # two Traditional characters, one Simplified one
    ("CEO 王明", "ceo王明"),
    ("乾燥", "干燥"),
    ("[UNK]好的", "好的"),
    ("這是一個測試！", "这是一个测试"),
    ("这是一个测试", "这是一个测试"),  # Simplified text is left alone
]


@pytest.mark.parametrize(("raw", "expected"), CHINESE)
def test_chinese_golden(raw, expected):
    assert normalize(raw, "zh") == expected
    assert normalize(expected, "zh") == expected


def test_traditional_and_simplified_meet():
    """Why the fold exists: the same sentence in either script scores as the same."""
    assert normalize("這個軟體很好用", "zh") == normalize("这个软体很好用", "zh")


def test_chinese_without_the_script_fold():
    assert normalize("這個，軟體。", "zh", NO_FOLD) == "這個軟體"
    assert normalize("这个", "zh", NO_FOLD) == "这个"
    assert normalize("這個", "zh", NO_FOLD) != normalize("这个", "zh", NO_FOLD)


def test_the_fold_maps_characters_and_never_swaps_words():
    assert to_simplified("軟體") == "软体"
    assert to_simplified("滑鼠") == "滑鼠"  # Taiwan's word for a computer mouse stays
    assert to_simplified("hello 123") == "hello 123"


@pytest.mark.parametrize(
    ("raw", "dropped", "kept"),
    [
        ("冰岛 (Iceland) 的首都", "冰岛的首都", "冰岛iceland的首都"),
        ("这本书很有名（王明，2001）。", "这本书很有名", "这本书很有名王明2001"),
    ],
)
def test_chinese_parentheses(raw, dropped, kept):
    assert normalize(raw, "zh") == dropped
    assert normalize(raw, "zh", KEEP) == kept


# --- Korean ----------------------------------------------------------------------------------

KOREAN = [
    ("안녕하세요, 여러분!", "안녕하세요여러분"),
    ("1,000번째", "1000번째"),
    ("2020년 3월 5일", "2020년3월5일"),
    ('"좋아요."라고 말했다', "좋아요라고말했다"),
    ("Anna Kim에게", "annakim에게"),
    ("1등, 2등, 3등", "1등2등3등"),
    ("그는 … 갔다", "그는갔다"),
    ("30분을", "30분을"),
    ("할 수 있다", "할수있다"),
    ("할수있다", "할수있다"),  # spacing varies between writers; both score the same
    ("'바다'가 있습니다.", "바다가있습니다"),
    ("19 500 명", "19500명"),
]


@pytest.mark.parametrize(("raw", "expected"), KOREAN)
def test_korean_golden(raw, expected):
    assert normalize(raw, "ko") == expected
    assert normalize(expected, "ko") == expected


def test_korean_syllables_typed_as_separate_jamo_are_composed():
    composed = "한글"
    decomposed = unicodedata.normalize("NFD", composed)
    assert len(decomposed) == 6
    # 한 is hieut, a, nieun and 글 is kiyeok, eu, rieul: three jamo each
    assert [code_point(ch) for ch in decomposed] == [
        "U+1112",
        "U+1161",
        "U+11AB",
        "U+1100",
        "U+1173",
        "U+11AF",
    ]
    assert [code_point(ch) for ch in normalize(decomposed, "ko")] == ["U+D55C", "U+AE00"]
    assert normalize(decomposed, "ko") == composed


@pytest.mark.parametrize(
    ("raw", "dropped", "kept"),
    [
        ("'서울(Seoul)'에서", "서울에서", "서울seoul에서"),
        ("10 kg(킬로그램) 정도", "10kg정도", "10kg킬로그램정도"),
    ],
)
def test_korean_parentheses(raw, dropped, kept):
    assert normalize(raw, "ko") == dropped
    assert normalize(raw, "ko", KEEP) == kept


# --- mixed zh-en -----------------------------------------------------------------------------

MIXED = [
    ("我今天去 shopping mall", "我今天去 shopping mall"),
    ("I don't know 這個", "i dont know 这个"),  # a contraction stays one word
    ("[UNK] 好的 okay", "好的 okay"),
    ("那個 presentation 很 OK！", "那个 presentation 很 ok"),
    ("we're 去吃饭", "were 去吃饭"),
    (holds("Let\u2019s go，走吧", "U+2019", "U+FF0C"), "lets go 走吧"),
    ("'hello' 你好", "hello 你好"),  # quotes around a word are punctuation
    ("rock 'n' roll", "rock n roll"),
    ("e-mail 發給我", "e mail 发给我"),
    ("iPhone13 很貴", "iphone13 很贵"),
    ("3,000 块", "3000 块"),
    ("OK 嗎？ OK 啊。", "ok 吗 ok 啊"),
]


@pytest.mark.parametrize(("raw", "expected"), MIXED)
def test_mixed_golden(raw, expected):
    assert normalize(raw, "zh-en") == expected
    assert normalize(expected, "zh-en") == expected


def test_mixed_parentheses_and_script_fold():
    assert normalize("(笑) 是这样吗", "zh-en") == "是这样吗"
    assert normalize("(笑) 是这样吗", "zh-en", KEEP) == "笑 是这样吗"
    assert normalize("這個 OK", "zh-en", NO_FOLD) == "這個 ok"


def test_empty_text_in_every_cjk_normalizer():
    for language in ("ja", "zh", "ko", "zh-en"):
        assert normalize("", language) == ""
        assert normalize("。、！？", language) == ""
        assert normalize("[UNK]", language) == ""
