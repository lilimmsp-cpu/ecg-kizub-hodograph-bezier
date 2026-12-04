@echo off
rem Запуск дашборду. Якщо кешу немає — спочатку проганяємо експеримент і аналіз осіб.
cd /d %~dp0
if not exist cache\dataset_main.pkl venv\Scripts\python -m src.run_experiment
if not exist results\identification_per_subject.csv venv\Scripts\python -m src.identification
venv\Scripts\streamlit run dashboard.py
