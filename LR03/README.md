# ЛР 3 — Класифікація

Wisconsin Breast Cancer: LR, SVM-linear, SVM-rbf, RF. Позитивний клас — malignant (1).

## Запуск (Python 3.12, PowerShell)

З папки LR03:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe run_lab.py
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

[Notebook](LR03_Shmahailo.ipynb) містить весь цикл і збережені результати. Для інтерактивного запуску встановіть `notebook` та виконайте всі комірки:

```powershell
.\.venv312\Scripts\python.exe -m pip install notebook
.\.venv312\Scripts\python.exe -m notebook
```

[Метрики](results/model_metrics.csv) · [Матриці помилок](results/confusion_matrices.png) · [Крос-валідація на train](results/cv_summary.csv).
