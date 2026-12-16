from collections.abc import Callable

from src.student_jobs.interfaces import Mapper
from src.student_jobs.text_utils import CONSONANTS, VOWELS, words


class LetterRatioMapper(Mapper):
    def map(self, record: str, emit: Callable) -> None:
        for word in words(record):
            vowels = sum(char in VOWELS for char in word)
            consonants = sum(char in CONSONANTS for char in word)
            emit(len(word), (vowels, consonants, 1))
