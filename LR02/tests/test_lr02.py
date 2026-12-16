"""Tests for the student MapReduce jobs (standard-library unittest)."""

import unittest
from collections import Counter

from src.student_jobs.clean_word_count.mapper import CleanWordCountMapper
from src.student_jobs.clean_word_count.reducer import CleanWordCountReducer
from src.student_jobs.letter_ratio.mapper import LetterRatioMapper
from src.student_jobs.letter_ratio.reducer import LetterRatioReducer
from src.student_jobs.long_word_count.mapper import LongWordCountMapper
from src.student_jobs.long_word_count.reducer import LongWordCountReducer
from src.student_jobs.text_utils import words


def mapped(mapper, record):
    pairs = []
    mapper.map(record, lambda key, value: pairs.append((key, value)))
    return pairs


def reduced(reducer, key, values):
    pairs = []
    reducer.reduce(key, iter(values), lambda k, v: pairs.append((k, v)))
    return pairs


class MapReduceTests(unittest.TestCase):
    def test_punctuation_and_case(self):
        self.assertEqual(list(words('Hello, HELLO! 123 тест-тест.')),
                         ['hello', 'hello', 'тест', 'тест'])

    def test_apostrophes(self):
        self.assertEqual(list(words("П'ять п’ять пʼять")), ['пять'] * 3)

    def test_empty_input(self):
        self.assertEqual(list(words('123 !? — _')), [])

    def test_clean_mapper(self):
        counts = Counter(k for k, _ in mapped(CleanWordCountMapper(),
                                             'Data, DATA!'))
        self.assertEqual(counts, {'data': 2})

    def test_length_boundary(self):
        self.assertEqual(mapped(LongWordCountMapper(), 'apple banana'),
                         [('banana', 1)])

    def test_count_reducers(self):
        for reducer in (CleanWordCountReducer(), LongWordCountReducer()):
            self.assertEqual(reduced(reducer, 'word', [1, 1, 1]),
                             [('word', 3)])

    def test_letter_mapper(self):
        self.assertEqual(mapped(LetterRatioMapper(), 'apple день ь'),
                         [(5, (2, 3, 1)), (4, (1, 2, 1)), (1, (0, 0, 1))])

    def test_letter_ratio(self):
        result = reduced(LetterRatioReducer(), 5, [(2, 3, 1), (2, 3, 1)])
        self.assertIn('vowels_pct=40.00%; consonants_pct=60.00%', result[0][1])
        self.assertIn('words=2', result[0][1])

    def test_no_classified_letters(self):
        result = reduced(LetterRatioReducer(), 1, [(0, 0, 1)])
        self.assertIn('vowels_pct=0.00%; consonants_pct=0.00%', result[0][1])


if __name__ == '__main__':
    unittest.main()
