@echo off
rem Construit Emaki.exe (modules du projet compiles) et le dossier dist\Emaki sans sources.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Venv introuvable : .venv\Scripts\python.exe
  pause
  exit /b 1
)
".venv\Scripts\python.exe" construire_exe.py %*
pause
