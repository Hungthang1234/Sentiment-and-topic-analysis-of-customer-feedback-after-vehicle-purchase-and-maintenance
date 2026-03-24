@echo off
chcp 65001 >nul
echo ================================================================================
echo              HỆ THỐNG PHÂN TÍCH CẢM XÚC XE HƠI
echo ================================================================================
echo.

echo [1/2] Kiểm tra model...
if not exist "models\sentiment_model.pkl" (
    echo ⚠ Model chưa được train!
    echo Đang train model... Vui lòng đợi 1-2 phút...
    echo.
    python train_model.py
    if errorlevel 1 (
        echo ❌ Lỗi khi train model!
        pause
        exit /b 1
    )
    echo ✓ Train model thành công!
    echo.
) else (
    echo ✓ Model đã tồn tại!
    echo.
)

echo [2/2] Khởi động web server...
echo ✓ Server sẽ chạy tại: http://localhost:8000
echo ✓ Thông tin model sẽ hiển thị trên web
echo.
echo 📌 Mở trình duyệt và truy cập: http://localhost:8000
echo 📌 Xem thông tin model, F1-Score, số samples ngay trên trang
echo 📌 Nhấn Ctrl+C để dừng server
echo.
echo ================================================================================
echo.

python chatbox_server.py

pause
