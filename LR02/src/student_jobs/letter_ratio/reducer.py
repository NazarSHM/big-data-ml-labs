from collections.abc import Callable, Iterable

from src.student_jobs.interfaces import Reducer


class LetterRatioReducer(Reducer):
    def reduce(
        self,
        key: int,
        values: Iterable[tuple[int, int, int]],
        emit: Callable,
    ) -> None:
        vowels = consonants = count = 0
        for v, c, n in values:
            vowels += v
            consonants += c
            count += n
        letters = vowels + consonants
        v_pct = 100 * vowels / letters if letters else 0.0
        c_pct = 100 * consonants / letters if letters else 0.0
        emit(
            key,
            f"words={count}; vowels={vowels}; consonants={consonants}; "
            f"mean_vowels={vowels / count:.3f}; "
            f"mean_consonants={consonants / count:.3f}; "
            f"vowels_pct={v_pct:.2f}%; consonants_pct={c_pct:.2f}%",
        )
