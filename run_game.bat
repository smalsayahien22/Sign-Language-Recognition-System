@echo off
rem إشارتي - desktop window (pywebview). Add --browser to open it in the browser instead, e.g.:  run_game.bat --browser
rem Other options: --video clip.mp4 (play a video instead of the camera), --dominant-hand right, --camera 1,
rem                --preview-width 1280 --jpeg-quality 95 (sharper picture), --no-auto-tune (do not touch the camera settings)
cd /d "%~dp0"
rem the virtual environment of docs/TEAM_SETUP.md (.venv) is used when it exists, else the Python on the PATH
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" src\game\app.py %*
) else (
  python src\game\app.py %*
)
pause
