from collections.abc import Callable

from src.student_jobs.interfaces import Mapper
from src.student_jobs.text_utils import words


class LongWordCountMapper(Mapper):
    def map(self, record: str, emit: Callable) -> None:
        for word in words(record):
            if len(word) > 5:
                emit(word, 1)
