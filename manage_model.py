"""
Script backup và quản lý model versions
"""
import os
import shutil
from datetime import datetime
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
BACKUP_DIR = os.path.join(BASE_DIR, "models", "backups")

def create_backup():
    """Tạo backup của model hiện tại"""
    if not os.path.exists(MODEL_PATH):
        print("❌ Không tìm thấy model để backup!")
        return False
    
    # Tạo thư mục backup nếu chưa có
    os.makedirs(BACKUP_DIR, exist_ok=True)
    
    # Tạo tên file backup với timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BACKUP_DIR, f"sentiment_model_{timestamp}.pkl")
    
    # Copy model
    shutil.copy2(MODEL_PATH, backup_path)
    
    file_size = os.path.getsize(backup_path) / (1024 * 1024)  # MB
    print(f"✅ Đã backup model thành công!")
    print(f"   Đường dẫn: {backup_path}")
    print(f"   Kích thước: {file_size:.2f} MB")
    
    return True

def list_backups():
    """Liệt kê tất cả các backup"""
    if not os.path.exists(BACKUP_DIR):
        print("📂 Chưa có backup nào")
        return []
    
    backups = [f for f in os.listdir(BACKUP_DIR) if f.endswith('.pkl')]
    backups.sort(reverse=True)
    
    if not backups:
        print("📂 Chưa có backup nào")
        return []
    
    print(f"\n📦 Danh sách backup ({len(backups)} file):\n")
    for i, backup in enumerate(backups, 1):
        backup_path = os.path.join(BACKUP_DIR, backup)
        file_size = os.path.getsize(backup_path) / (1024 * 1024)
        timestamp = backup.replace('sentiment_model_', '').replace('.pkl', '')
        date_str = f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]} {timestamp[9:11]}:{timestamp[11:13]}:{timestamp[13:15]}"
        print(f"  {i}. {backup}")
        print(f"     Thời gian: {date_str}")
        print(f"     Kích thước: {file_size:.2f} MB\n")
    
    return backups

def restore_backup(backup_filename):
    """Khôi phục model từ backup"""
    backup_path = os.path.join(BACKUP_DIR, backup_filename)
    
    if not os.path.exists(backup_path):
        print(f"❌ Không tìm thấy backup: {backup_filename}")
        return False
    
    # Backup model hiện tại trước khi restore
    if os.path.exists(MODEL_PATH):
        print("📦 Đang backup model hiện tại...")
        create_backup()
    
    # Restore
    shutil.copy2(backup_path, MODEL_PATH)
    print(f"✅ Đã khôi phục model từ backup: {backup_filename}")
    
    return True

def get_model_info():
    """Hiển thị thông tin model hiện tại"""
    if not os.path.exists(MODEL_PATH):
        print("❌ Không tìm thấy model!")
        return
    
    file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    modified_time = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))
    
    print("\n" + "="*70)
    print("THÔNG TIN MODEL HIỆN TẠI")
    print("="*70)
    print(f"📂 Đường dẫn: {MODEL_PATH}")
    print(f"📏 Kích thước: {file_size:.2f} MB")
    print(f"📅 Cập nhật lần cuối: {modified_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load và test model
    try:
        model = joblib.load(MODEL_PATH)
        print(f"✅ Model có thể load thành công")
        print(f"📊 Classes: {', '.join(model.classes_)}")
    except Exception as e:
        print(f"❌ Lỗi khi load model: {e}")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("\n" + "="*70)
        print("QUẢN LÝ MODEL - SENTIMENT ANALYSIS")
        print("="*70)
        print("\nCách sử dụng:")
        print("  python manage_model.py info      - Xem thông tin model hiện tại")
        print("  python manage_model.py backup    - Tạo backup model")
        print("  python manage_model.py list      - Liệt kê các backup")
        print("  python manage_model.py restore <filename> - Khôi phục từ backup")
        print("\nVí dụ:")
        print("  python manage_model.py backup")
        print("  python manage_model.py restore sentiment_model_20251214_210833.pkl")
        print("="*70 + "\n")
        sys.exit(0)
    
    command = sys.argv[1].lower()
    
    if command == "info":
        get_model_info()
    
    elif command == "backup":
        print("\n📦 Đang tạo backup...\n")
        create_backup()
    
    elif command == "list":
        list_backups()
    
    elif command == "restore":
        if len(sys.argv) < 3:
            print("❌ Vui lòng chỉ định tên file backup!")
            print("Ví dụ: python manage_model.py restore sentiment_model_20251214_210833.pkl")
        else:
            restore_backup(sys.argv[2])
    
    else:
        print(f"❌ Lệnh không hợp lệ: {command}")
        print("Chạy 'python manage_model.py' để xem hướng dẫn")
