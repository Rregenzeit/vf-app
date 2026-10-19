@echo off
cd /d %~dp0
start "" "%USERPROFILE%\anaconda3\envs\visionforge\pythonw.exe" main.py
