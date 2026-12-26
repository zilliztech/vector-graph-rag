"""Phrase normalization for entity and relation keys."""

import re
import string
import sys
import unicodedata

import pytest

from vector_graph_rag.graph.builder import GraphBuilder
from vector_graph_rag.llm.extractor import processing_phrases
from vector_graph_rag.models import Document


def old_processing_phrases(phrase: str) -> str:
    """The HippoRAG normalization the published evaluation was run with."""
    if not phrase:
        return ""
    return re.sub(r"[^A-Za-z0-9 ]", " ", phrase.lower()).strip()


def _latin_letters() -> list:
    return [
        chr(cp)
        for cp in range(0x80, sys.maxunicode + 1)
        if "LATIN" in unicodedata.name(chr(cp), "")
    ]


ASCII_SAMPLES = [
    "",
    "   ",
    "Barack Obama",
    "O'Brien",
    "New York, N.Y.",
    "state-of-the-art",
    "C++ & C#",
    "  padded\ttext\n",
    "1990s (approx.)",
    string.printable,
    "".join(chr(cp) for cp in range(128)),
]

LATIN_SAMPLES = [
    "Café",
    "Beyoncé Knowles",
    "Ångström",
    "Zürich, Schweiß",
    "François Mitterrand",
    "Nguyễn Văn A",
    "Łódź",
    "İstanbul",
    "Ærøskøbing",
    "ﬁnance",
    "ℓ",
    "１２３ ＡＢＣ",
    "ᵃᵇ",
    "x² × ½ — “quoted” – € £",
    "".join(chr(cp) for cp in range(0x80, 0x370)),
]


@pytest.mark.parametrize("phrase", ASCII_SAMPLES)
def test_ascii_output_matches_old_regex(phrase):
    assert processing_phrases(phrase) == old_processing_phrases(phrase)


@pytest.mark.parametrize("form", ["NFC", "NFD"])
@pytest.mark.parametrize("phrase", LATIN_SAMPLES)
def test_accented_latin_output_matches_old_regex(phrase, form):
    phrase = unicodedata.normalize(form, phrase)
    assert processing_phrases(phrase) == old_processing_phrases(phrase)


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_every_latin_letter_matches_old_regex(form):
    for char in _latin_letters():
        phrase = unicodedata.normalize(form, f"a{char}b {char}")
        assert processing_phrases(phrase) == old_processing_phrases(phrase), (
            f"U+{ord(char):04X} {unicodedata.name(char)}"
        )


def test_combining_marks_after_ascii_letters_are_replaced():
    for cp in range(0x300, 0x370):
        phrase = f"e{chr(cp)}x"
        assert processing_phrases(phrase) == old_processing_phrases(phrase)


@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("张三", "张三"),
        ("阿里巴巴", "阿里巴巴"),
        ("Москва", "москва"),
        ("القاهرة", "القاهرة"),
        ("東京タワー", "東京タワー"),
        ("서울", "서울"),
        ("Αθήνα", "αθήνα"),
        ("שלום", "שלום"),
        ("२०२४", "२०२४"),
        ("๒๕๖๗", "๒๕๖๗"),
    ],
)
def test_non_latin_letters_and_digits_are_kept(phrase, expected):
    assert processing_phrases(phrase) == expected


@pytest.mark.parametrize(
    "phrase",
    [
        "हिन्दी",  # Devanagari vowel sign and virama
        "กิน",  # Thai vowel sign above
        "مُحَمَّد",  # Arabic harakat
        "й",  # Cyrillic, decomposed form
    ],
)
def test_marks_on_non_latin_letters_are_kept(phrase):
    for form in ("NFC", "NFD"):
        phrase = unicodedata.normalize(form, phrase)
        assert processing_phrases(phrase) == phrase.lower()


@pytest.mark.parametrize(
    "first, second",
    [
        ("张三", "李四"),
        ("Иванов", "Петров"),
        ("राम", "रम"),  # differ only in a vowel sign
        ("กิน", "กน"),  # differ only in a vowel sign
    ],
)
def test_different_non_latin_names_stay_different(first, second):
    assert processing_phrases(first)
    assert processing_phrases(first) != processing_phrases(second)


@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("张三、李四。", "张三 李四"),
        ("「北京」", "北京"),
        ("Москва — столица!", "москва   столица"),
        ("مرحبا، العالم؟", "مرحبا  العالم"),
        ("東京・大阪", "東京 大阪"),
    ],
)
def test_non_latin_punctuation_is_replaced_with_space(phrase, expected):
    assert processing_phrases(phrase) == expected


def test_mixed_scripts_keep_latin_rules():
    assert processing_phrases("Café 张三") == "caf  张三"
    assert processing_phrases("iPhone手机") == "iphone手机"


def test_graph_builder_keeps_chinese_entities_and_relations_apart():
    doc = Document(
        page_content="张三就职于阿里巴巴。李四出生于北京。",
        metadata={
            "triplets": [
                ["张三", "就职于", "阿里巴巴"],
                ["李四", "出生于", "北京"],
            ]
        },
    )
    result = GraphBuilder().build_from_documents([doc])

    assert sorted(e.name for e in result.entities) == sorted(["张三", "阿里巴巴", "李四", "北京"])
    assert sorted(r.text for r in result.relations) == [
        "张三 就职于 阿里巴巴",
        "李四 出生于 北京",
    ]
