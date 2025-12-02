# 🚗 AI Đánh Giá Xe Hơi - Sentiment Analysis

Hệ thống phân tích cảm xúc (sentiment analysis) và đề xuất rating cho bình luận về xe hơi.

## ✨ Tính năng

- 🤖 **Phân tích cảm xúc tự động**: Xác định bình luận là tích cực, trung lập hay tiêu cực
- ⭐ **Đề xuất rating**: Gợi ý số sao phù hợp (1-5 sao)
- 📊 **Độ tin cậy**: Hiển thị xác suất cho mỗi loại cảm xúc
- 💬 **Giao diện đẹp**: Web interface hiện đại, dễ sử dụng

## 📋 Yêu cầu

- Python 3.10 trở lên
- Các thư viện: pandas, numpy, scikit-learn, joblib

## 🚀 Cách sử dụng

### Bước 1: Train Model (Lần đầu tiên)

```bash
cd "c:\Users\ADMIN\Downloads\ThucTap-20251120T185101Z-1-001\ThucTap"
.venv\Scripts\python.exe train_model.py
```

Script này sẽ:
- Load dữ liệu từ các file CSV trong folder "Đánh giá và xếp hạng xe hơi"
- Xử lý và làm sạch dữ liệu
- Train model TF-IDF + Logistic Regression
- Lưu model vào `models/sentiment_model.pkl`

### Bước 2: Khởi động Chatbox

```bash
.venv\Scripts\python.exe chatbox_server.py
```

Server sẽ chạy tại: **http://localhost:8000**

### Bước 3: Sử dụng Chatbox

1. Mở trình duyệt và truy cập http://localhost:8000
2. Nhập bình luận về xe vào ô text
3. Nhấn nút "Phân Tích" hoặc Ctrl+Enter
4. Xem kết quả:
   - **Cảm xúc**: positive/neutral/negative
   - **Đánh giá dự kiến**: Số sao tương ứng
   - **Độ tin cậy**: Xác suất cho mỗi loại cảm xúc

## 📊 Model Performance

Model được train với khoảng 3,300 records từ 10 hãng xe đầu tiên:

- **Accuracy**: ~78%
- **F1-macro**: ~60%
- **Phân bố dữ liệu**:
  - Positive: 64%
  - Neutral: 32%
  - Negative: 4%

## 🎯 Ví dụ

**Input**: "This car is amazing! Great fuel efficiency and smooth ride."
**Output**: 
- Cảm xúc: POSITIVE
- Rating: 4-5 ⭐ (Tích cực)
- Độ tin cậy: positive: 85%, neutral: 12%, negative: 3%

**Input**: "The service was terrible, waited 3 hours for oil change."
**Output**:
- Cảm xúc: NEGATIVE
- Rating: 1-2 ⭐ (Tiêu cực)
- Độ tin cậy: negative: 70%, neutral: 20%, positive: 10%

## 📁 Cấu trúc Files

```
ThucTap/
├── train_model.py          # Script train model
├── chatbox_server.py       # Web server cho chatbox
├── models/
│   └── sentiment_model.pkl # Model đã train
└── Đánh giá và xếp hạng xe hơi/
    └── *.csv               # Dữ liệu training
```

## 🛠️ Tùy chỉnh

### Thay đổi Port Server

Trong `chatbox_server.py`, dòng cuối:
```python
run_server(8000)  # Đổi thành port khác nếu cần
```

### Train lại Model với nhiều dữ liệu hơn

Trong `train_model.py`, thay đổi:
```python
MAX_SAMPLES = 10000  # Tăng để dùng nhiều data hơn
files = glob.glob(...) [:10]  # Bỏ [:10] để dùng tất cả files
```

## 🐛 Xử lý lỗi

### Lỗi: "No module named 'gradio'"
✅ Không cần Gradio! Chatbox dùng HTML thuần, không cần thư viện phức tạp.

### Lỗi: "Model not found"
✅ Chạy `train_model.py` trước khi chạy `chatbox_server.py`

### Lỗi: "Port already in use"
✅ Thay đổi port trong `chatbox_server.py` hoặc đóng ứng dụng đang dùng port 8000

## 📝 Notes

- Model sử dụng TF-IDF + Logistic Regression (nhanh, hiệu quả)
- Dữ liệu được chuẩn hóa: lowercase, loại bỏ HTML/URL, ký tự đặc biệt
- Sentiment được ánh xạ từ rating:
  - Rating ≤ 2: Negative
  - Rating = 3: Neutral  
  - Rating ≥ 4: Positive

## 🎓 Mở rộng

Có thể nâng cấp hệ thống với:
- Fine-tune BERT/DistilBERT cho độ chính xác cao hơn
- Thêm phân tích chủ đề (topic modeling) với BERTopic
- Tích hợp database để lưu lịch sử phân tích
- API RESTful cho mobile app
- Dashboard để theo dõi insights

## 👨‍💻 Tác giả

Sentiment Analysis System for Car Reviews
Built with ❤️ using Python, scikit-learn, and vanilla HTML/CSS/JS
