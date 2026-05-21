#!/usr/bin/env sh
if [ -x ".venv/bin/python" ]; then
  .venv/bin/python -m streamlit run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
else
  python3 -m streamlit run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
fi
