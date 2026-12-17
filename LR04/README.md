# ЛР 4 — Кластеризація та PCA

Wine (178 × 13): StandardScaler, PCA, K-means, silhouette, ARI та перевірка стабільності.

## Запуск (Python 3.12, PowerShell)

З папки LR04:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe run_lab.py
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

[Notebook](LR04_Shmahailo.ipynb) містить усі етапи та збережені результати, працює також окремо від скриптів. Для інтерактивного запуску встановіть `notebook`:

```powershell
.\.venv312\Scripts\python.exe -m pip install notebook
.\.venv312\Scripts\python.exe -m notebook
```

[Plan](PLAN.md) · [Метрики](results/model_metrics.csv) · [Стабільність](results/stability_summary.csv) · [PCA](results/pca_comparison.png).
