# ЛР 4 — Кластеризація та PCA

Wine (178 × 13): масштабування, PCA, K-means, silhouette, ARI та перевірка стабільності кластеризації.

## Запуск

Python 3.12, PowerShell, папка `LR04`:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe run_lab.py
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

Для інтерактивного запуску [ноутбука](LR04_Shmahailo.ipynb):

```powershell
.\.venv312\Scripts\python.exe -m pip install notebook
.\.venv312\Scripts\python.exe -m notebook
```

[План](PLAN.md) · [Метрики](results/model_metrics.csv) · [Стабільність](results/stability_summary.csv) · [PCA](results/pca_comparison.png)
