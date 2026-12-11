@echo off
cd /d C:\camera_recorder
start "" http://127.0.0.1:8000
uvicorn app:app --host 0.0.0.0 --port 8000