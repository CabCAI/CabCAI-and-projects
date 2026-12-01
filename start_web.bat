@echo off
REM Start local web server and open the page in the default browser.
REM localhost is a secure context, which browsers require for motion sensors.
title IMU Fall Detection Server
start "IMU Server" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_server.ps1"
timeout /t 3 >nul
start "" http://localhost:8000/
echo.
echo Server is running in the "IMU Server" window. Close that window to stop it.
timeout /t 5 >nul
