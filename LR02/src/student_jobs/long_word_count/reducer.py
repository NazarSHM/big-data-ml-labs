from collections.abc import Callable, Iterable

from src.student_jobs.interfaces import Reducer


class LongWordCountReducer(Reducer):
    def reduce(self, key: str, values: Iterable[int], emit: Callable) -> None:
        emit(key, sum(values))
