@echo off
cd /d "%~dp0"

if exist "Scripts\activate.bat" (
    call Scripts\activate.bat
) else if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python dataset_review_tool.py
pause
