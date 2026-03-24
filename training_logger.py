"""
Logging system for model training
"""
import os
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "models", "logs")
LOG_FILE = os.path.join(LOG_DIR, "training_history.json")

def save_training_log(log_data):
    """Lưu log training vào file JSON"""
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Đọc log cũ
    history = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
        except:
            history = []
    
    # Thêm log mới
    log_data['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    history.append(log_data)
    
    # Giữ tối đa 20 log gần nhất
    if len(history) > 20:
        history = history[-20:]
    
    # Lưu lại
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    
    # Lưu log mới nhất riêng (để web dễ đọc)
    latest_file = os.path.join(LOG_DIR, "latest_training.json")
    with open(latest_file, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Đã lưu training log: {LOG_FILE}")
    
def get_latest_training_info():
    """Lấy thông tin training gần nhất"""
    latest_file = os.path.join(LOG_DIR, "latest_training.json")
    
    if not os.path.exists(latest_file):
        return None
    
    try:
        with open(latest_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None

def get_training_history():
    """Lấy lịch sử training"""
    if not os.path.exists(LOG_FILE):
        return []
    
    try:
        with open(LOG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return []
