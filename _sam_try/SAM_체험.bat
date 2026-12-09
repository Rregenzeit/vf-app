@echo off
cd /d %~dp0
"%USERPROFILE%\anaconda3\envs\visionforge\python.exe" sam_try.py %*
