"""Prompt validation: gibberish, accidental key presses and prompts too short to mean anything.

Gibberish uses the `gibberish-detector` package, a character-level Markov chain: the score is
the mean -log probability of each letter following the one before it, so higher is stranger.
The package ships no trained model; `gibberish_model.json` is trained on English text with
`python -m app.guardrails.validation big.txt` (Norvig's big.txt, from the package's repository).
"""

import re
import string
import sys
from collections.abc import Callable
from pathlib import Path

from gibberish_detector import detector, serializer, trainer

from app.guardrails.base import Block

MODEL_PATH = Path(__file__).with_name("gibberish_model.json")

GIBBERISH = "That looks like accidental typing. Please check your question and try again."
TOO_SHORT = "That is too short to answer. Please ask a full question about your documents."
NO_SUBJECT = Block("prompt_validation", TOO_SHORT)  # "how much is it?"

# The prompt is gibberish when at least this share of its letters is in gibberish words.
GIBBERISH_SHARE = 0.6
MIN_KEY_RUN = 4  # "asdf"
_KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_KEY_RUNS = _KEY_ROWS + tuple(row[::-1] for row in _KEY_ROWS)

_WORD = re.compile(r"[^\W\d_]+")
_REPEATED = re.compile(r"(.)\1{3,}")  # one key held down: "aaaa"

# Small talk that names no subject, next to spaCy's stop words ("what", "is", "the", ...).
_FILLER = frozenset({"hi", "hello", "hey", "ok", "okay", "yes", "test", "testing", "thanks", "lol"})


def _is_key_run(word: str) -> bool:
    return len(word) >= MIN_KEY_RUN and any(word in row for row in _KEY_RUNS)


class PromptValidator:
    def __init__(
        self, is_known_word: Callable[[str], bool], stop_words: frozenset[str], max_score: float
    ) -> None:
        self.markov = detector.create_from_model(str(MODEL_PATH), max_score)
        self.is_known_word = is_known_word
        self.ignored = stop_words | _FILLER

    def is_gibberish_word(self, word: str) -> bool:
        word = word.lower()
        if _is_key_run(word) or _REPEATED.search(word):
            return True
        # Real words can have rare letter pairs ("html", "lazy"): the vocabulary decides first.
        return not self.is_known_word(word) and self.markov.is_gibberish(word)

    def _has_subject(self, words: list[str], text: str) -> bool:
        shouting = text.upper() == text
        return any(
            # "What is IT?": an acronym is a subject even when it spells a stop word.
            (len(w) > 1 and w.isupper() and not shouting)
            or (len(w) > 1 and w.lower() not in self.ignored)
            # Languages written without spaces or with one-character words.
            or not w.isascii()
            for w in words
        )

    def check(self, text: str) -> Block | None:
        """NO_SUBJECT when only the conversation so far could give the question a meaning."""
        words = _WORD.findall(text)
        letters = sum(map(len, words))
        if not letters:
            return Block("prompt_validation", TOO_SHORT)
        gibberish = sum(len(w) for w in words if self.is_gibberish_word(w))
        if gibberish >= GIBBERISH_SHARE * letters:
            return Block("prompt_validation", GIBBERISH)
        if not self._has_subject(words, text):
            return NO_SUBJECT
        return None


def train(corpus: Path) -> None:
    text = corpus.read_text(encoding="utf-8", errors="ignore").lower()
    model = trainer.train_on_content(text, string.ascii_lowercase)
    MODEL_PATH.write_text(serializer.serialize(model) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    train(Path(sys.argv[1]))
