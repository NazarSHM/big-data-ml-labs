# ЛР 2 — MapReduce

Завдання для [MapReduceLab](https://github.com/KostyaMoonlight/MapReduceLab):

- `clean_word_count` — підрахунок очищених слів.
- `long_word_count` — підрахунок слів довжиною понад 5 літер.
- `letter_ratio` — статистика голосних і приголосних за довжиною слів.

## Локальний запуск

Python 3.12, папка `LR02`, без додаткових залежностей:

```powershell
py -3.12 demo.py
py -3.12 -m unittest discover -s tests -v
```

[Результати](data/lr02_results/) · [Вхідні дані](data/lr02_input/)

## Запуск у MapReduceLab

Клонуйте навчальний фреймворк. Скопіюйте `src/student_jobs/`, `data/lr02_input/` та `run_lr02.py` у відповідні місця, зберігши структуру папок. У корені фреймворку:

```powershell
py -3.12 run_lr02.py --input data/lr02_input --output data/output/lr02
```

Результати зберігаються у `data/output/lr02/`.
