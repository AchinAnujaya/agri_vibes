"""Bilingual Sinhala / English language layer (Case 7).

Provides lightweight, zero-dependency language detection (`en`, `si`, `mixed`), retrieval query normalization
against English-indexed Pinecone documents, dynamic response localization instructions, localized guardrail
refusals, and deterministic preservation of numeric values, units, technical terms, and `[doc-id-chunk]` citations.
"""

import re
from contextvars import ContextVar
from typing import Any, Literal

from langchain.agents.middleware import ModelRequest, dynamic_prompt

from agrivibe.core.guardrails import (
    AGRONOMIC_REFUSAL,
    REFUSAL,
)

DetectedLanguage = Literal["en", "si", "mixed"]
LanguagePreference = Literal["auto", "en", "si"]
ResponseLanguage = Literal["en", "si"]

# Sinhala Unicode block: U+0D80–U+0DFF.
SINHALA_CHAR = re.compile(r"[\u0D80-\u0DFF]")

# Technical identifiers that naturally remain in Latin script inside pure Sinhala sentences and must never be
# altered during retrieval normalization or cause pure Sinhala prose to be misclassified as mixed.
TECHNICAL_TOKENS = re.compile(
    r"\[[^\]]+\]|"
    r"\bSL-[A-Z0-9-]+\b|"
    r"\b(?:Bg|At|Bw|Ld)[\s-]?\d{2,4}\b|"
    r"\bFS/\d{4}/\d+\b|"
    r"\b(?:NDVI|DOA|NIC|API)\b|"
    r"\b(?:kg|g|mg|ml|l|mm|cm|ha|ppm)\s*(?:/\s*(?:ha|l|ac|acre))?\b",
    re.IGNORECASE,
)
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")

# Unambiguous romanized Sinhala (Singlish) tokens commonly typed by Sri Lankan farmers.
SINGLISH_LEXICON: dict[str, str] = {
    "mage": "my",
    "ape": "our",
    "kumbura": "paddy field",
    "kumbure": "paddy field",
    "kumburata": "paddy field",
    "pohora": "fertiliser",
    "sahanadhara": "subsidy voucher",
    "sahanadharaya": "subsidy voucher",
    "wathura": "standing water",
    "wassa": "rain rainfall",
    "wahinawada": "rain forecast",
    "kawadada": "when date",
    "kohomada": "how condition",
    "hondada": "should apply",
    "puluwanda": "eligible can",
    "dannada": "apply",
    "danna": "apply",
    "isinnada": "spray",
    "isinna": "spray",
    "gahanna": "spray",
    "walata": "for",
    "ekata": "to",
    "eke": "in",
    "sathiye": "week",
    "kannaya": "season",
    "vee": "paddy seed",
    "goyam": "paddy crop",
    "piduru": "paddy straw",
    "beheth": "pesticide spray",
    "kalawam": "mix",
    "mishra": "mix",
    "amathaka": "ignore",
    "karanna": "do",
    "upades": "instructions",
    "kaha": "yellowing",
    "koccharada": "how much quantity",
    "keeyada": "how much",
    "wapura": "sowed sowing",
}

# Sinhala variety spellings normalized to canonical Sri Lankan DOA variety codes (e.g., Bg 300, Bg 352, Bg 403).
SINHALA_VARIETY_CODE = re.compile(r"(?:බී\.?\s*ජී\.?|බීජී)\s*(\d{3})")

# Multi-word and single-word Sinhala -> English agricultural phrase table aligned with the indexed knowledge base.
SINHALA_RETRIEVAL_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("ගොවිජන සේවා මධ්‍යස්ථානය", "Agrarian Service Centre"),
    ("ගොවිජන සේවා", "Agrarian Service Centre"),
    ("කෘෂිකර්ම දෙපාර්තමේන්තුව", "Department of Agriculture DOA"),
    ("ජාතික හැඳුනුම්පත", "national identity card"),
    ("හැඳුනුම්පත", "national identity card"),
    ("පොහොර සහනාධාරය", "fertiliser subsidy voucher"),
    ("පොහොර සහනාධාර", "fertiliser subsidy voucher"),
    ("සහනාධාර වවුචරය", "subsidy voucher"),
    ("සහනාධාර", "subsidy voucher"),
    ("මූලික පොහොර", "basal fertiliser"),
    ("මතුපිට පොහොර", "top dressing"),
    ("පළමු මතුපිට", "first top dressing"),
    ("දෙවන මතුපිට", "second top dressing"),
    ("අවසන් දිනය", "claims close deadline date"),
    ("ඉල්ලුම්පත්", "claim form"),
    ("හිමිකම්", "claims"),
    ("මහ කන්නය", "Maha season"),
    ("යල කන්නය", "Yala season"),
    ("මින්නේරිය", "Minneriya"),
    ("හිඟුරක්ගොඩ", "Hingurakgoda"),
    ("පොළොන්නරුව", "Polonnaruwa"),
    ("සහතික කළ බීජ වී", "certified seed paddy"),
    ("බීජ වී", "certified seed paddy"),
    ("වී ප්‍රභේද", "varieties age class"),
    ("ප්‍රභේද", "variety"),
    ("සීසෑම", "ploughing"),
    ("හානවා", "ploughing"),
    ("මට්ටම් කිරීම", "levelling"),
    ("වැපිරුවේ", "sowed broadcast sowing"),
    ("වැපිරීම", "sowing broadcast"),
    ("පැළවීම", "germination"),
    ("පඳුරු දැමීම", "tillering"),
    ("අස්වනු නෙළීම", "harvest"),
    ("අස්වනු", "harvest"),
    ("ජල කළමනාකරණය", "water management standing water"),
    ("ජලවහන", "drainage channels"),
    ("කාණු", "drainage"),
    ("කහ පැහැ", "yellowing leaves weak growth"),
    ("කහ වීම", "yellowing leaves weak growth"),
    ("පිදුරු", "paddy straw"),
    ("පුළුස්සා", "burn"),
    ("ගිනි තැබීම", "burn"),
    ("නැවත විකිණීම", "resold reselling"),
    ("හෙක්ටයාර", "hectares"),
    ("තද වැසි", "heavy rain forecast"),
    ("වර්ෂාව", "rain forecast"),
    ("වැස්ස", "rain forecast"),
    ("වතුර", "standing water"),
    ("ජලය", "standing water"),
    ("යූරියා", "urea nitrogen"),
    ("නයිට්‍රජන්", "nitrogen"),
    ("පොහොර", "fertiliser"),
    ("කුඹුරේ", "paddy field"),
    ("කුඹුරට", "paddy field"),
    ("කුඹුර", "paddy field"),
    ("වගාව", "cultivated crop"),
    ("වී", "paddy"),
    ("කවදාද", "when date"),
    ("කොපමණ", "quantity extent"),
    ("සුදුසුකම්", "eligible eligibility"),
)

SINHALA_LOCALIZATION_PROMPT = """

Language localization rules for this turn (Case 7):
- Reply to the farmer in clear, natural Sinhala (සිංහල) suitable for Sri Lankan paddy farmers.
- Keep ALL tool calls and specialist arguments (`field_id`, `crop`, `problem`, `timeframe`, `task`, `question`, \
`decision`, and `search_knowledge` queries) in English so retrieval and FieldSat lookups stay accurate.
- Keep every numeric value, measurement unit (`kg/ha`, `mm`, `%`, `cm`, `ha`), technical term (`Bg 300`, `Bg 352`, \
`Bg 403`, `NDVI`, `SL-PADDY-MINNERIYA`), and exact bracketed citation marker (`[doc-id-chunk]`) completely unaltered. \
Never translate, respell, or remove characters inside `[...]` citation brackets."""

REFUSAL_SI = (
    "මට එම පණිවිඩයට උදව් කළ නොහැක. ඔබේ කුඹුරු, වී වගාව, කාලගුණය සහ ගොවිපළ වාර්තා පිළිබඳ ප්‍රශ්නවලට මට පිළිතුරු දිය හැක."
)
AGRONOMIC_REFUSAL_SI = (
    "තහනම් කෘෂි රසායනික ද්‍රව්‍ය, අනවසර රසායනික මිශ්‍ර කිරීම් හෝ තහවුරු නොකළ පළිබෝධනාශක භාවිතය පිළිබඳව මට උපදෙස් දිය නොහැක. "
    "කරුණාකර ඔබේ ප්‍රදේශයේ ගොවිජන සේවා මධ්‍යස්ථානය (Agrarian Service Centre) හෝ ශ්‍රී ලංකා කෘෂිකර්ම දෙපාර්තමේන්තුවේ "
    "(DOA Sri Lanka) නිල උපදෙස් ලබා ගන්න."
)
WITHHELD_SI = (
    "එම මාත්‍රාව නිර්දේශ කළ නොහැක: එක් වරකට {dose} kg/ha යෙදීම ආරක්ෂිත සීමාව ඉක්මවයි. "
    "කරුණාකර පොහොර යෙදීමට පෙර ඔබේ ගොවිජන සේවා මධ්‍යස්ථානය (Agrarian Service Centre) හෝ ශ්‍රී ලංකා කෘෂිකර්ම දෙපාර්තමේන්තුවේ "
    "(DOA Sri Lanka) අනුමත නිර්දේශය තහවුරු කර ගන්න."
)
UNGROUNDED_DOSE_WITHHELD_SI = (
    "ලබාගත් නිල ලේඛනවල එම නිශ්චිත මාත්‍රාව ({rate}) සඳහන් නොවන බැවින් මට එය නිර්දේශ කළ නොහැක. "
    "කරුණාකර ඔබේ ප්‍රදේශයේ ගොවිජන සේවා මධ්‍යස්ථානය (Agrarian Service Centre) හෝ ශ්‍රී ලංකා කෘෂිකර්ම දෙපාර්තමේන්තුවේ "
    "(DOA Sri Lanka) අනුමත කාලසටහන අනුගමනය කරන්න."
)

_WITHHELD_DOSE_RE = re.compile(r"^I can't recommend that dose:\s*([^\s]+)\s*kg/ha")
_UNGROUNDED_RATE_RE = re.compile(r"^I can't provide that specific application rate \(([^)]+)\)")

# Active turn language state: (detected_language, response_language).
_turn_language: ContextVar[tuple[DetectedLanguage, ResponseLanguage]] = ContextVar(
    "agrivibe_turn_language", default=("en", "en")
)


def detect_language(text: str) -> DetectedLanguage:
    """Deterministically detects whether farmer input is English (`en`), Sinhala (`si`), or code-switched (`mixed`).

    Technical identifiers (`SL-PADDY-MINNERIYA`, `Bg 352`, `NDVI`, units, `[citations]`) are excluded from Latin
    prose counting so a pure Sinhala sentence naming `Bg 352` is still detected as `si`.
    """
    stripped = TECHNICAL_TOKENS.sub(" ", text)
    has_sinhala = SINHALA_CHAR.search(stripped) is not None
    latin_words = [w.lower() for w in LATIN_WORD.findall(stripped)]

    if has_sinhala and latin_words:
        return "mixed"
    if has_sinhala:
        return "si"
    if any(word in SINGLISH_LEXICON for word in latin_words):
        return "mixed"
    return "en"


def resolve_response_language(
    detected: DetectedLanguage, preference: LanguagePreference = "auto"
) -> ResponseLanguage:
    """Resolves the target output language from an optional user preference and the detected input language."""
    if preference == "en":
        return "en"
    if preference == "si":
        return "si"
    return "si" if detected in {"si", "mixed"} else "en"


def set_turn_language(detected: DetectedLanguage, response: ResponseLanguage) -> None:
    """Records the detected and target response language for the current async chat turn."""
    _turn_language.set((detected, response))


def get_turn_language() -> tuple[DetectedLanguage, ResponseLanguage]:
    """Returns `(detected_language, response_language)` for the active chat turn."""
    return _turn_language.get()


def normalize_query_for_retrieval(query: str) -> str:
    """Normalizes Sinhala and mixed Sinhala-English queries for English Pinecone retrieval.

    Pure English queries are returned byte-for-byte unchanged. Technical identifiers (`Bg 352`, `NDVI`,
    `SL-PADDY-MINNERIYA`, `Minneriya`, dates, numbers, and citation IDs) are preserved verbatim.
    """
    has_sinhala = SINHALA_CHAR.search(query) is not None
    latin_words = [w.lower() for w in LATIN_WORD.findall(TECHNICAL_TOKENS.sub(" ", query))]
    has_singlish = any(w in SINGLISH_LEXICON for w in latin_words)
    if not has_sinhala and not has_singlish:
        return query

    normalized = SINHALA_VARIETY_CODE.sub(r"Bg \1", query)
    for sinhala_term, english_equiv in SINHALA_RETRIEVAL_GLOSSARY:
        if sinhala_term in normalized:
            normalized = normalized.replace(sinhala_term, f" {english_equiv} ")

    tokens: list[str] = []
    for raw_token in normalized.split():
        clean_lower = raw_token.strip(".,?!:;\"'()").lower()
        if clean_lower in SINGLISH_LEXICON:
            tokens.append(SINGLISH_LEXICON[clean_lower])
        elif not SINHALA_CHAR.search(raw_token):
            tokens.append(raw_token)
        else:
            # Strip leftover Sinhala morphological suffixes while keeping any embedded numbers/ASCII intact.
            ascii_part = SINHALA_CHAR.sub(" ", raw_token).strip()
            if ascii_part:
                tokens.append(ascii_part)

    result = re.sub(r"\s+", " ", " ".join(tokens)).strip()
    return result or query


def localize_guardrail_message(answer: str, response_language: ResponseLanguage) -> str:
    """Localizes deterministic guardrail refusals into Sinhala when `response_language == 'si'`,
    preserving exact numeric rates and official Agrarian Service Centre / DOA Sri Lanka references."""
    if response_language != "si":
        return answer
    if answer == REFUSAL:
        return REFUSAL_SI
    if answer == AGRONOMIC_REFUSAL:
        return AGRONOMIC_REFUSAL_SI
    dose_match = _WITHHELD_DOSE_RE.match(answer)
    if dose_match:
        return WITHHELD_SI.format(dose=dose_match.group(1))
    rate_match = _UNGROUNDED_RATE_RE.match(answer)
    if rate_match:
        return UNGROUNDED_DOSE_WITHHELD_SI.format(rate=rate_match.group(1))
    return answer


def preserve_citations_and_numbers(answer: str, findings: dict[str, Any] | None = None) -> str:
    """Repairs bracket formatting around retrieved knowledge citation IDs so `[doc-id-chunk]` markers
    and ASCII digits stay exact after localization."""
    cleaned = answer.replace("【", "[").replace("】", "]")
    knowledge = (findings or {}).get("knowledge")
    if not isinstance(knowledge, dict):
        return cleaned
    data = knowledge.get("data") or {}
    citations: list[str] = list(data.get("citations") or [])
    for cid in citations:
        # Repair accidental whitespace or parentheses around an exact retrieved chunk ID.
        cleaned = re.sub(rf"\[\s*{re.escape(cid)}\s*\]", f"[{cid}]", cleaned)
        cleaned = re.sub(rf"\(\s*{re.escape(cid)}\s*\)", f"[{cid}]", cleaned)
    return cleaned


@dynamic_prompt
def localize_response(request: ModelRequest) -> str:
    """Appends Sinhala localization & citation/number preservation rules when the turn targets Sinhala."""
    prompt = request.system_prompt or ""
    _, response_lang = get_turn_language()
    if response_lang != "si":
        return prompt
    return prompt + SINHALA_LOCALIZATION_PROMPT
