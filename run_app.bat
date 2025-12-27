@echo off
chcp 65001 > nul
echo ---------------------------------------------------
echo 🚀 KHOI DONG HE THONG NHAN DIEN PHUONG TIEN
echo ---------------------------------------------------
echo.

:: Chuyen den thu muc chua file bat
cd /d "%~dp0"

:: Kiem tra thu muc python_project
if not exist "python_project" (
    echo [LOI] Khong tim thay thu muc 'python_project'!
    pause
    exit /b
)

cd python_project

echo [1/3] Kich hoat moi truong ao (venv)...
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo [LOI] Khong tim thay moi truong ao 'venv'!
    echo Vui long chay: python -m venv venv
    pause
    exit /b
)

echo [2/3] Kiem tra thu vien...
python -c "import cv2; import flask; print('   - Thu vien OK')" || (
    echo [LOI] Thieu thu vien hoac loi Python!
    echo Dang cai dat lai thu vien...
    pip install -r requirements_vehicle.txt
    if %errorlevel% neq 0 (
        echo [LOI] Khong the cai dat thu vien.
        pause
        exit /b
    )
)

echo [3/3] Dang khoi dong server...
echo.
echo ===================================================
echo    Truy cap: http://localhost:5001
echo    Nhan Ctrl + C de dung server
echo ===================================================
echo.

python app_vehicle_detection.py

if %errorlevel% neq 0 (
    echo.
    echo [LOI] Chuong trinh gap loi va da dung lai (Ma loi: %errorlevel%).
    echo Hay kiem tra thong bao loi o tren.
    pause
) else (
    echo.
    echo Server da dung.
    pause
)
