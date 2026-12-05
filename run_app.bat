@echo off
title Project Argus — Industrial Defect Detection Terminal
echo =====================================================================
echo PROJECT ARGUS — BOSCH TIER-1 INDUSTRIAL QUALITY SYSTEM
echo =====================================================================
echo Activating Python Virtual Environment...
call venv\Scripts\activate
echo Launching Streamlit Dashboard...
streamlit run src\evaluation\dashboard_app.py
pause
