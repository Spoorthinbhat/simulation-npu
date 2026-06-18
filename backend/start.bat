@echo off
set PATH=C:\Users\Spoorthi_NBhat\AppData\Roaming\Python\Python314\Scripts;%PATH%
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
