"""
Script train model sentiment analysis và tạo chatbox Gradio
"""
import os
import glob
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import joblib
import gradio as gr

warnings.filterwarnings('ignore')

# ===== CẤU HÌNH =====
DATA_DIR = r"c:\Users\ADMIN\Downloads\ThucTap-20251120T185101Z-1-001\ThucTap\Đánh giá và xếp hạng xe hơi"
MODEL_PATH = r"c:\Users\ADMIN\Downloads\ThucTap-20251120T185101Z-1-001\ThucTap\models\sentiment_model.pkl"
RANDOM_STATE = 42

# ===== HÀM TIỆN ÍCH =====
def normalize_text(s):
    """Chuẩn hóa text"""
    if not isinstance(s, str):
        s = "" if pd.isna(s) else str(s)
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)  # bỏ HTML
    s = re.sub(r"http\S+|www\.\S+", " ", s)  # bỏ URL
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)  # bỏ ký tự lặp
    s = re.sub(r"\s+", " ", s).strip()
    return s

def rating_to_sentiment(r):
    """Chuyển rating thành sentiment"""
    try:
        val = float(r)
        if val <= 2.0:
            return "negative"
        elif val >= 4.0:
            return "positive"
        else:
            return "neutral"
    except:
        return None

def extract_brand_from_filename(path):
    """Trích xuất tên hãng từ filename"""
    base = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r'(?i)^scrap+p?ed?_?car?_?reviews?[_-]?', '', base)
    brand = re.sub(r'[_-]+', ' ', base).strip()
    return brand.title()

def load_all_csv_files():
    """Load tất cả CSV files và gộp lại"""
    patterns = [
        "Scraped_Car_Review_*.csv",
        "Scraped_Car_Reviews_*.csv", 
        "Scrapped_Car_Review_*.csv",
        "Scrapped_Car_Reviews_*.csv"
    ]
    
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(DATA_DIR, pattern)))
    files = sorted(set(files))
    
    print(f"Tìm thấy {len(files)} CSV files")
    
    combined_rows = []
    for i, filepath in enumerate(files, 1):
        try:
            brand = extract_brand_from_filename(filepath)
            
            # Đọc CSV với nhiều encoding khác nhau
            df = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip')
                    break
                except:
                    continue
            
            if df is None or df.empty:
                continue
            
            # Tìm cột text và rating
            text_col = None
            rating_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if text_col is None and any(x in col_lower for x in ['review', 'text', 'comment']):
                    text_col = col
                if rating_col is None and any(x in col_lower for x in ['rating', 'star', 'score']):
                    rating_col = col
            
            if text_col is None:
                # Nếu không tìm thấy, dùng cột đầu tiên có text dài
                text_col = df.select_dtypes(include=['object']).columns[0]
            
            # Xử lý dữ liệu
            df['text_clean'] = df[text_col].apply(normalize_text)
            df = df[df['text_clean'].str.len() > 10]  # Chỉ giữ text có độ dài > 10
            
            if rating_col:
                df['rating'] = pd.to_numeric(df[rating_col], errors='coerce')
                df['sentiment'] = df['rating'].apply(rating_to_sentiment)
            else:
                df['rating'] = np.nan
                df['sentiment'] = None
            
            # Tạo dataframe chuẩn
            out_df = pd.DataFrame({
                'brand': brand,
                'text': df['text_clean'],
                'rating': df['rating'],
                'sentiment': df['sentiment']
            })
            
            combined_rows.append(out_df)
            
            if i % 10 == 0:
                print(f"Đã xử lý {i}/{len(files)} files...")
                
        except Exception as e:
            print(f"Lỗi khi đọc {filepath}: {e}")
            continue
    
    if not combined_rows:
        raise ValueError("Không load được file CSV nào!")
    
    combined = pd.concat(combined_rows, ignore_index=True)
    combined = combined.dropna(subset=['text', 'sentiment', 'brand'])
    
    print(f"\nTổng số records: {len(combined)}")
    print(f"Phân bố sentiment:\n{combined['sentiment'].value_counts()}")
    
    return combined

def train_model(df):
    """Train model TF-IDF + Logistic Regression"""
    print("\n===== TRAINING MODEL =====")
    
    X = df['text']
    y = df['sentiment']
    groups = df['brand']
    
    # Chia train/test theo brand (tránh data leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    
    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    
    # Tạo pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=3,
            max_features=100_000
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=RANDOM_STATE
        ))
    ])
    
    # Train
    print("\nĐang training...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    print("\n===== KẾT QUẢ ĐÁNH GIÁ =====")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"F1-macro score: {f1_score(y_test, y_pred, average='macro'):.4f}")
    
    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel đã được lưu tại: {MODEL_PATH}")
    
    return pipeline

def create_chatbox(model):
    """Tạo Gradio chatbox interface"""
    
    def sentiment_to_rating(sent):
        """Chuyển sentiment thành rating range"""
        mapping = {
            'positive': '4-5 ⭐ (Tích cực)',
            'neutral': '3 ⭐ (Trung lập)', 
            'negative': '1-2 ⭐ (Tiêu cực)'
        }
        return mapping.get(sent, '—')
    
    def predict_sentiment(user_message, chat_history):
        """Xử lý tin nhắn từ user"""
        if not user_message or not user_message.strip():
            return "", chat_history
        
        # Chuẩn hóa text
        clean_text = normalize_text(user_message)
        
        # Dự đoán
        pred = model.predict([clean_text])[0]
        
        # Lấy xác suất
        try:
            probs = model.predict_proba([clean_text])[0]
            labels = model.classes_
            prob_text = " | ".join([f"{lbl}: {p*100:.1f}%" for lbl, p in zip(labels, probs)])
        except:
            prob_text = ""
        
        # Tạo câu trả lời
        rating_hint = sentiment_to_rating(pred)
        answer = f"🤖 **Phân tích:**\n"
        answer += f"• **Cảm xúc:** {pred.upper()}\n"
        answer += f"• **Đánh giá dự kiến:** {rating_hint}\n"
        if prob_text:
            answer += f"• **Độ tin cậy:** {prob_text}"
        
        chat_history = chat_history + [(user_message, answer)]
        return "", chat_history
    
    # Tạo giao diện Gradio
    with gr.Blocks(title="AI Đánh Giá Xe Hơi", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🚗 AI Đánh Giá Cảm Xúc & Rating Xe Hơi
        
        Nhập bình luận của khách hàng về xe hơi, AI sẽ phân tích cảm xúc và đề xuất rating phù hợp.
        
        **Hướng dẫn:**
        - ⭐ 4-5 sao: Đánh giá tích cực
        - ⭐ 3 sao: Đánh giá trung lập
        - ⭐ 1-2 sao: Đánh giá tiêu cực
        """)
        
        chatbot = gr.Chatbot(
            height=400,
            label="Cuộc trò chuyện",
            show_label=True
        )
        
        with gr.Row():
            msg = gr.Textbox(
                placeholder="Nhập bình luận của bạn về xe...",
                label="Bình luận",
                lines=3,
                scale=4
            )
            submit_btn = gr.Button("Gửi", variant="primary", scale=1)
        
        clear_btn = gr.ClearButton([msg, chatbot], value="Xóa lịch sử")
        
        gr.Examples(
            examples=[
                ["This car is amazing! Great fuel efficiency and smooth ride."],
                ["The service was terrible, waited 3 hours for oil change."],
                ["Average car, nothing special but gets the job done."],
                ["Love the interior design, but the price is too high."],
                ["Worst purchase ever! Engine problems after 2 months."]
            ],
            inputs=msg,
            label="Ví dụ"
        )
        
        # Kết nối sự kiện
        msg.submit(predict_sentiment, [msg, chatbot], [msg, chatbot])
        submit_btn.click(predict_sentiment, [msg, chatbot], [msg, chatbot])
    
    return demo

def main():
    """Hàm chính"""
    print("===== KHỞI ĐỘNG HỆ THỐNG =====\n")
    
    # Kiểm tra model đã tồn tại chưa
    if os.path.exists(MODEL_PATH):
        print(f"Tìm thấy model đã train tại: {MODEL_PATH}")
        load_existing = input("Bạn có muốn sử dụng model này không? (y/n): ").lower()
        
        if load_existing == 'y':
            print("Đang load model...")
            model = joblib.load(MODEL_PATH)
            print("✓ Load model thành công!")
        else:
            print("\nĐang load và xử lý dữ liệu...")
            df = load_all_csv_files()
            model = train_model(df)
    else:
        print("Chưa có model, đang train model mới...")
        print("\nĐang load và xử lý dữ liệu...")
        df = load_all_csv_files()
        model = train_model(df)
    
    # Tạo và chạy chatbox
    print("\n===== KHỞI ĐỘNG CHATBOX =====")
    demo = create_chatbox(model)
    print("\n✓ Chatbox đã sẵn sàng!")
    print("🌐 Mở trình duyệt để sử dụng chatbox...")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)

if __name__ == "__main__":
    main()
