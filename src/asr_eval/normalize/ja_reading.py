"""Japanese readings and romaji, so that Japanese text can be shown with how it is read.

- `kana_to_romaji` is a pure function: katakana or hiragana in, Hepburn romaji out.
- `romaji` reads a sentence with fugashi and unidic-lite, then romanizes it word by word.
  The readings are machine-made. The dictionary picks one reading per word and is
  sometimes wrong for names and numbers, and it prefers some formal readings (明日 comes
  out as "asu", though people mostly say "ashita"). Say so wherever these are shown.
- Romaji follows the pronunciation: long vowels get a macron (tōkyō), and the particles
  は, へ and を are written wa, e and o. The one exception is えい, which is written "ei"
  (sensei), as Hepburn does, although it is said as a long e.

`reading` is what reading-level CER is counted on: the sentence in katakana,
as the dictionary says it is pronounced.
"""

from dataclasses import dataclass
from functools import lru_cache

import fugashi

_LONG = "ー"
_SOKUON = "ッ"
_MACRON = str.maketrans("aiueo", "āīūēō")
_VOWELS = "aiueoāīūēō"
_PUNCTUATION = str.maketrans({"。": ".", "、": ",", "？": "?", "！": "!", "「": '"', "」": '"'})

_DIGRAPHS = {
    "キャ": "kya", "キュ": "kyu", "キョ": "kyo", "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
    "シャ": "sha", "シュ": "shu", "ショ": "sho", "ジャ": "ja", "ジュ": "ju", "ジョ": "jo",
    "チャ": "cha", "チュ": "chu", "チョ": "cho", "ヂャ": "ja", "ヂュ": "ju", "ヂョ": "jo",
    "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo", "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo",
    "ビャ": "bya", "ビュ": "byu", "ビョ": "byo", "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo",
    "ミャ": "mya", "ミュ": "myu", "ミョ": "myo", "リャ": "rya", "リュ": "ryu", "リョ": "ryo",
    "シェ": "she", "ジェ": "je", "チェ": "che", "ティ": "ti", "ディ": "di", "トゥ": "tu",
    "ドゥ": "du", "テュ": "tyu", "デュ": "dyu", "ファ": "fa", "フィ": "fi", "フェ": "fe",
    "フォ": "fo", "フュ": "fyu", "ウィ": "wi", "ウェ": "we", "ウォ": "wo", "ヴァ": "va",
    "ヴィ": "vi", "ヴェ": "ve", "ヴォ": "vo", "ツァ": "tsa", "ツィ": "tsi", "ツェ": "tse",
    "ツォ": "tso", "イェ": "ye", "クァ": "kwa", "グァ": "gwa",
}  # fmt: skip
_SINGLES = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヰ": "i", "ヱ": "e", "ヲ": "o", "ヴ": "vu",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "ya", "ュ": "yu", "ョ": "yo", "ヮ": "wa",
}  # fmt: skip


def to_katakana(text: str) -> str:
    """Hiragana to katakana; everything else is left alone."""
    return "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in text)


def kana_to_romaji(kana: str) -> str:
    """Hepburn romaji for a kana string. Characters that aren't kana pass through.

    - ー lengthens the vowel before it: トーキョー is "tōkyō".
    - ッ doubles the next consonant ("gakkō"), and is written "t" before "ch" ("matcha").
    - ン is "n", and "n'" before a vowel or y, so コンヤ ("kon'ya") differs from コニャ.
    """
    text = to_katakana(kana)
    out: list[str] = []
    double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == _LONG:
            if out and out[-1] and out[-1][-1] in "aiueo":
                out[-1] = out[-1][:-1] + out[-1][-1].translate(_MACRON)
            i += 1
            continue
        if ch == _SOKUON:
            double = True
            i += 1
            continue
        pair = text[i : i + 2]
        if pair in _DIGRAPHS:
            syllable, step = _DIGRAPHS[pair], 2
        elif ch in _SINGLES:
            syllable, step = _SINGLES[ch], 1
        elif ch == "ン":
            nxt = text[i + 1 : i + 3]
            following = _DIGRAPHS.get(nxt) or _SINGLES.get(nxt[:1], "")
            syllable, step = ("n'" if following[:1] in tuple("aiueoy") else "n"), 1
        else:
            syllable, step = ch, 1
        if double:
            if syllable.startswith("ch"):
                syllable = "t" + syllable
            elif syllable[:1].isalpha() and syllable[:1] not in _VOWELS:
                syllable = syllable[0] + syllable
            double = False
        out.append(syllable)
        i += step
    return "".join(out)


@dataclass(frozen=True)
class Token:
    surface: str
    kana: str | None  # the dictionary's reading, spelled out (トウキョウ); None if it has none
    pron: str | None  # how it is pronounced (トーキョー)
    pos1: str
    pos2: str


@lru_cache(maxsize=1)
def _tagger() -> fugashi.Tagger:
    return fugashi.Tagger()


def tokenize(text: str) -> list[Token]:
    """The sentence as dictionary words, each with its reading where the dictionary has one."""
    tokens = []
    for word in _tagger()(text):
        feature = word.feature
        tokens.append(
            Token(
                surface=word.surface,
                kana=getattr(feature, "kana", None) or None,
                pron=getattr(feature, "pron", None) or None,
                pos1=feature.pos1 or "",
                pos2=feature.pos2 or "",
            )
        )
    return tokens


def spoken_kana(token: Token) -> str:
    """The kana to romanize: the pronunciation, but with えい kept as written (sensei)."""
    if not token.pron:
        return token.kana or token.surface
    if token.kana and len(token.kana) == len(token.pron):
        return "".join(
            "イ" if said == _LONG and written == "イ" else said
            for written, said in zip(token.kana, token.pron, strict=True)
        )
    return token.pron


def reading(text: str) -> str:
    """The text as it is read, in katakana, for reading-level CER.

    Pass the normalized surface (`normalize(text, "ja")`). The reading depends on nothing
    else, so two sides with the same surface always have the same reading.

    - Each word becomes the dictionary's pronunciation: 東京 and とうきょう both give
      トーキョー, and the particle は gives ワ.
    - A word the dictionary has no reading for keeps its text, with hiragana written as
      katakana. Digits and Latin letters are such words: `10時` gives `10ジ`.

    The readings are machine-made: one per word, sometimes wrong for names and numbers,
    and formal in places (明日 gives アス). docs/METRICS.md lists the known limits.
    """
    return "".join(
        to_katakana(token.pron or token.kana or token.surface) for token in tokenize(text)
    )


def _attaches_to_previous(token: Token) -> bool:
    """Endings read as part of the word before them: -mashita, -te, -san."""
    return token.pos1 in ("助動詞", "接尾辞", "補助記号") or (
        token.pos1 == "助詞" and token.pos2 == "接続助詞"
    )


def romaji(text: str) -> str:
    """A machine-made romaji reading of a Japanese sentence, word by word.

    Words are separated by spaces; verb endings, the connective particle て and suffixes are
    joined to the word before them, and a prefix (お, ご) to the word after with a hyphen.
    Text without a dictionary reading (Latin letters, digits) is kept as it is.
    """
    # A word is one or more kana segments, joined by hyphens after a prefix. The kana of a
    # word's parts is put together before it is romanized, so a ッ at the end of a verb stem
    # doubles the consonant of the ending that follows (まわっ + て is "mawatte").
    words: list[list[str]] = []
    join_next = False
    for token in tokenize(text):
        kana = spoken_kana(token)
        if words and join_next:
            words[-1].append(kana)
        elif words and _attaches_to_previous(token):
            words[-1][-1] += kana
        else:
            words.append([kana])
        join_next = token.pos1 == "接頭辞"
    return " ".join(
        "-".join(kana_to_romaji(segment).translate(_PUNCTUATION) for segment in word)
        for word in words
    )
