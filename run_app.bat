@echo off
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
) else (
  python -m streamlit run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
)
