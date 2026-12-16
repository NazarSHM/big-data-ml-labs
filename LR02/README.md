# ЛР 2 — MapReduce

Реалізація трьох завдань для [MapReduceLab](https://github.com/KostyaMoonlight/MapReduceLab):

- `clean_word_count` — підрахунок очищених слів.
- `long_word_count` — підрахунок слів довжиною понад 5 літер.
- `letter_ratio` — статистика голосних і приголосних за довжиною слів.

## Запуск (Python 3.12)

У папці `LR02`, без додаткових залежностей:

```powershell
py -3.12 demo.py
py -3.12 -m unittest discover -s tests -p test_lr02.py -v
```

Результати: [`data/lr02_results/`](data/lr02_results/). `demo.py` — локальна послідовна перевірка.

## Запуск у навчальному фреймворку

Клонуйте MapReduceLab, скопіюйте вміст `LR02` до його кореня, об'єднавши `src` і `data`, не замінюючи оригінальний код. У корені фреймворку:

```powershell
py -3.12 run_lr02.py
```

Результати фреймворку: `data/output/lr02/`.
