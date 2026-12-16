"""Shared tokenization for the three MapReduce tasks."""

import re
import unicodedata
from collections.abc import Iterator

VOWELS = frozenset("aeiouаеєиіїоуюя")
CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyzбвгґджзйклмнпрстфхцчшщ")
WORD_PATTERN = re.compile(r"[a-zа-щьюяіїєґ]+(?:['’ʼ][a-zа-щьюяіїєґ]+)*")
APOSTROPHES = str.maketrans("", "", "'’ʼ")


def words(record: str) -> Iterator[str]:
    """Yield lowercase Ukrainian/English words without punctuation."""
    text = unicodedata.normalize("NFC", str(record)).lower()
    for match in WORD_PATTERN.finditer(text):
        yield match.group().translate(APOSTROPHES)
