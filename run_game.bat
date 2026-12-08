@echo off
rem إشارتي - desktop window (pywebview). Add --browser to open it in the browser instead, e.g.:  run_game.bat --browser
rem Other options: --video clip.mp4 (play a video instead of the camera), --dominant-hand right, --camera 1
cd /d "%~dp0"
python src\game\app.py %*
pause
