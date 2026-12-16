@echo off
rem Builds the screensaver (all its scenes): Screensaver\lakeside\lakeside.scr
cd /d "%~dp0"
python -m pip install -q -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --windowed --onedir --name lakeside --distpath Screensaver --workpath build --specpath build --hidden-import terrace --hidden-import vishnu lakeside.py
if errorlevel 1 goto :fail
copy /y Screensaver\lakeside\lakeside.exe Screensaver\lakeside\lakeside.scr >nul
echo.
echo Done: %~dp0Screensaver\lakeside\lakeside.scr
echo Right-click lakeside.scr and choose Install.
goto :eof
:fail
echo Build failed.
