"""PII in the question, found with Microsoft Presidio (runs locally).

Names, email addresses and phone numbers are masked before any external model sees the
question. Card numbers, bank accounts and government IDs block it.
"""

import logging
from dataclasses import dataclass

import tldextract.tldextract
from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import (
    InAadhaarRecognizer,
    InPanRecognizer,
    InPassportRecognizer,
    InVoterRecognizer,
    UkNinoRecognizer,
)
from spacy.language import Language

from app.guardrails.base import Block

SPACY_MODEL = "en_core_web_md"

MASKED = ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER")
BLOCKED = {
    "CREDIT_CARD": "a card number",
    "IBAN_CODE": "a bank account number",
    "US_BANK_NUMBER": "a bank account number",
    "US_SSN": "a government ID number",
    "US_ITIN": "a government ID number",
    "US_PASSPORT": "a government ID number",
    "US_DRIVER_LICENSE": "a government ID number",
    "UK_NHS": "a government ID number",
    "UK_NINO": "a government ID number",
    "IN_AADHAAR": "a government ID number",
    "IN_PAN": "a government ID number",
    "IN_PASSPORT": "a government ID number",
    "IN_VOTER": "a government ID number",
}
MAX_NAME_WORDS = 4

# Presidio checks email domains with tldextract, which otherwise downloads the public suffix
# list on first use. Its bundled copy is enough, and questions never trigger a request.
tldextract.tldextract.TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
# Presidio logs each skipped entity type; it must never log what was typed.
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)


@dataclass(frozen=True)
class PiiResult:
    text: str  # the question with personal data masked
    masked: tuple[str, ...]  # entity types, in order of appearance
    block: Block | None = None
    values: tuple[tuple[str, str], ...] = ()  # (entity type, what it hides); never logged


class PiiGuard:
    def __init__(self, min_score: float) -> None:
        engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": SPACY_MODEL}])
        engine.load()
        self.nlp: Language = engine.nlp["en"]
        self.analyzer = AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])
        for recognizer in (  # not enabled by default
            InAadhaarRecognizer,
            InPanRecognizer,
            InPassportRecognizer,
            InVoterRecognizer,
            UkNinoRecognizer,
        ):
            self.analyzer.registry.add_recognizer(recognizer())
        self.min_score = min_score

    @staticmethod
    def _plausible(hit: RecognizerResult, text: str) -> bool:
        if hit.entity_type == "UK_NHS":  # its checksum also fits 1 in 11 phone numbers
            return "nhs" in text.lower()
        if hit.entity_type != "PERSON":
            return True
        # The English model tags acronyms ("mfa") and whole foreign phrases as people.
        words = text[hit.start : hit.end].split()
        if len(words) == 1:
            return words[0].istitle()
        return len(words) <= MAX_NAME_WORDS

    def check(self, text: str) -> PiiResult:
        hits = [
            hit
            for hit in self.analyzer.analyze(
                text,
                language="en",
                entities=[*MASKED, *BLOCKED],
                score_threshold=self.min_score,
            )
            if self._plausible(hit, text)
        ]
        for hit in hits:
            if what := BLOCKED.get(hit.entity_type):
                message = f"Your question contains {what}. Please remove it and ask again."
                return PiiResult(text, (), Block("pii", message))

        # Overlapping hits: the surest, then the longest, wins.
        chosen: list[RecognizerResult] = []
        for hit in sorted(hits, key=lambda h: (-h.score, h.start - h.end)):
            if all(hit.end <= c.start or hit.start >= c.end for c in chosen):
                chosen.append(hit)
        chosen.sort(key=lambda h: h.start)
        masked = text
        for hit in reversed(chosen):
            masked = f"{masked[: hit.start]}<{hit.entity_type}>{masked[hit.end :]}"
        return PiiResult(
            masked,
            tuple(dict.fromkeys(h.entity_type for h in chosen)),
            values=tuple((h.entity_type, text[h.start : h.end]) for h in chosen),
        )
