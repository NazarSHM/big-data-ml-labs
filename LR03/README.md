# ЛР 3 — Класифікація

Wisconsin Breast Cancer: логістична регресія, SVM (linear, RBF), випадковий ліс. Позитивний клас — malignant (1).

## Запуск

Python 3.12, PowerShell, папка `LR03`:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe run_lab.py
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

Для інтерактивного запуску [ноутбука](LR03_Shmahailo.ipynb):

```powershell
.\.venv312\Scripts\python.exe -m pip install notebook
.\.venv312\Scripts\python.exe -m notebook
```

[Метрики](results/model_metrics.csv) · [Матриці помилок](results/confusion_matrices.png) · [Крос-валідація](results/cv_summary.csv)
