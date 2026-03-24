# 🚗 AI Đánh Giá Xe Hơi - Sentiment Analysis System

Hệ thống phân tích cảm xúc cho đánh giá xe hơi sử dụng Machine Learning.

## 📋 Tính năng

- ✅ Phân loại sentiment: **POSITIVE**, **NEUTRAL**, **NEGATIVE**
- ⭐ Đề xuất rating: 1-5 sao
- 📊 Hiển thị độ tin cậy theo từng class
- 🌐 Giao diện web thân thiện
- 💾 Quản lý và backup model dễ dàng

## 🚀 Cách sử dụng nhanh

### Cách 1: Chạy file BAT (Đơn giản nhất)
```bash
# Double-click file run_web.bat
# Hoặc trong terminal:
.\run_web.bat
```

### Cách 2: Chạy thủ công
```bash
# Train model (lần đầu tiên)
python train_model.py

# Khởi động web server
python chatbox_server.py

# Trình duyệt tự động mở: http://localhost:8000
```

## 📦 Quản lý Model

```bash
# Xem thông tin model
python manage_model.py info

# Backup model hiện tại
python manage_model.py backup

# Liệt kê các backup
python manage_model.py list

# Khôi phục từ backup
python manage_model.py restore sentiment_model_20251214_210950.pkl

# Train lại model (ghi đè model cũ)
python train_model.py
```

## 📊 Hiệu suất Model

- **Accuracy**: 91.0%
- **F1-Macro**: 90.9%
- **Negative F1**: 94.6% (Rất tốt!)
- **Neutral F1**: 87.1%
- **Positive F1**: 90.8%

Chi tiết: Xem file `models/MODEL_INFO.txt`

## 📁 Cấu trúc thư mục

```
├── models/
│   ├── sentiment_model.pkl      # Model chính (3MB)
│   ├── backups/                 # Các phiên bản backup
│   └── MODEL_INFO.txt           # Thông tin chi tiết model
├── Đánh giá và xếp hạng xe hơi/ # Dữ liệu training (50 CSV files)
├── train_model.py               # Script train model
├── chatbox_server.py            # Web server
├── manage_model.py              # Quản lý model
├── test_model.py                # Test model với mẫu
├── run_web.bat                  # Chạy web nhanh
├── HUONG_DAN_NHANH.txt          # Hướng dẫn nhanh
└── HUONG_DAN_SU_DUNG.txt        # Hướng dẫn chi tiết
```

## 🛠️ Cài đặt

```bash
# Cài đặt các thư viện cần thiết
pip install pandas numpy scikit-learn joblib

# Tùy chọn: Gradio interface
pip install gradio
```

## 📝 Ví dụ sử dụng trong code

```python
import joblib
import re

# Load model
model = joblib.load("models/sentiment_model.pkl")

# Hàm chuẩn hóa text
def normalize_text(s):
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# Dự đoán
text = "Great car, love it!"
clean_text = normalize_text(text)
prediction = model.predict([clean_text])[0]
probabilities = model.predict_proba([clean_text])[0]

print(f"Sentiment: {prediction}")
print(f"Probabilities: {dict(zip(model.classes_, probabilities))}")
```

## 🧪 Test Model

```bash
# Test với các mẫu có sẵn
python test_model.py
```

Kết quả mẫu:
```
✅ "The service was terrible..." → NEGATIVE (53.8%)
✅ "Worst car ever..." → NEGATIVE (89.1%)
✅ "Great car, love it!" → POSITIVE (96.3%)
```

## 📄 Tài liệu

- `HUONG_DAN_NHANH.txt` - Hướng dẫn sử dụng nhanh
- `HUONG_DAN_SU_DUNG.txt` - Hướng dẫn chi tiết đầy đủ
- `models/MODEL_INFO.txt` - Thông tin kỹ thuật model

## 🔧 Kỹ thuật

- **Thuật toán**: Logistic Regression
- **Vector hóa**: TfidfVectorizer (ngram 1-2, max 50k features)
- **Dữ liệu**: 9,999 samples (cân bằng 3 classes)
- **Train/Test split**: 80/20

## 📞 Hỗ trợ

Nếu có vấn đề, kiểm tra:
1. Model đã được train chưa? (`python manage_model.py info`)
2. Port 8000 có bị chiếm không?
3. Đã cài đủ thư viện chưa?

## 🎯 Roadmap

- [ ] Thêm nhiều ngôn ngữ (tiếng Việt)
- [ ] Tích hợp topic modeling
- [ ] API REST endpoint
- [ ] Docker container

---

**Version**: 1.0  
**Date**: December 2025  
**Model**: Sentiment Analysis for Car Reviews
