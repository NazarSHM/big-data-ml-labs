from collections.abc import Callable

from src.student_jobs.interfaces import Mapper
from src.student_jobs.text_utils import words


class CleanWordCountMapper(Mapper):
    def map(self, record: str, emit: Callable) -> None:
        for word in words(record):
            emit(word, 1)
