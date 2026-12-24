@echo off
rem Emaki - migration en un clic : installe cette version dans une installation d Emaki existante.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0migrer_emaki.ps1" %*
echo.
pause
