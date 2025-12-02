"""
Script nhanh để tạo chatbox với model đơn giản
"""
import os
import glob
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import joblib
import gradio as gr

warnings.filterwarnings('ignore')

# ===== CẤU HÌNH =====
DATA_DIR = r"c:\Users\ADMIN\Downloads\ThucTap-20251120T185101Z-1-001\ThucTap\Đánh giá và xếp hạng xe hơi"
MODEL_PATH = r"c:\Users\ADMIN\Downloads\ThucTap-20251120T185101Z-1-001\ThucTap\models\sentiment_model_quick.pkl"
RANDOM_STATE = 42
MAX_SAMPLES = 10000  # Giới hạn số samples để train nhanh

# ===== HÀM TIỆN ÍCH =====
def normalize_text(s):
    """Chuẩn hóa text"""
    if not isinstance(s, str):
        s = "" if pd.isna(s) else str(s)
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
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

def load_sample_data():
    """Load một số file CSV làm mẫu"""
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))[:10]  # Chỉ lấy 10 files đầu
    
    print(f"Đang load {len(files)} CSV files...")
    
    all_data = []
    for filepath in files:
        try:
            # Thử đọc với các encoding khác nhau
            df = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip', nrows=500)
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
                text_col = df.select_dtypes(include=['object']).columns[0]
            
            if rating_col:
                df['text_clean'] = df[text_col].apply(normalize_text)
                df['rating'] = pd.to_numeric(df[rating_col], errors='coerce')
                df['sentiment'] = df['rating'].apply(rating_to_sentiment)
                
                df = df[df['text_clean'].str.len() > 10]
                df = df.dropna(subset=['sentiment'])
                
                all_data.append(df[['text_clean', 'sentiment']].rename(columns={'text_clean': 'text'}))
                print(f"✓ Loaded {len(df)} records từ {os.path.basename(filepath)}")
        except Exception as e:
            print(f"✗ Lỗi: {os.path.basename(filepath)}")
            continue
    
    if not all_data:
        raise ValueError("Không load được dữ liệu!")
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Giới hạn số lượng
    if len(combined) > MAX_SAMPLES:
        combined = combined.sample(MAX_SAMPLES, random_state=RANDOM_STATE)
    
    print(f"\nTổng: {len(combined)} records")
    print(f"Phân bố:\n{combined['sentiment'].value_counts()}")
    
    return combined

def train_model(df):
    """Train model nhanh"""
    print("\n===== TRAINING MODEL =====")
    
    X = df['text']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_features=50_000
        )),
        ('clf', LogisticRegression(
            max_iter=500,
            class_weight='balanced',
            random_state=RANDOM_STATE
        ))
    ])
    
    print("Đang training...")
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    print("\n===== KẾT QUẢ =====")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"F1-macro: {f1_score(y_test, y_pred, average='macro'):.3f}")
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n✓ Model saved: {MODEL_PATH}")
    
    return pipeline

def create_chatbox(model):
    """Tạo Gradio chatbox"""
    
    def sentiment_to_rating(sent):
        mapping = {
            'positive': '4-5 ⭐ (Tích cực)',
            'neutral': '3 ⭐ (Trung lập)', 
            'negative': '1-2 ⭐ (Tiêu cực)'
        }
        return mapping.get(sent, '—')
    
    def predict_sentiment(user_message, chat_history):
        if not user_message or not user_message.strip():
            return "", chat_history
        
        clean_text = normalize_text(user_message)
        pred = model.predict([clean_text])[0]
        
        try:
            probs = model.predict_proba([clean_text])[0]
            labels = model.classes_
            prob_text = " | ".join([f"{lbl}: {p*100:.1f}%" for lbl, p in zip(labels, probs)])
        except:
            prob_text = ""
        
        rating_hint = sentiment_to_rating(pred)
        answer = f"🤖 **Phân tích:**\n"
        answer += f"• **Cảm xúc:** {pred.upper()}\n"
        answer += f"• **Đánh giá dự kiến:** {rating_hint}\n"
        if prob_text:
            answer += f"• **Độ tin cậy:** {prob_text}"
        
        chat_history = chat_history + [(user_message, answer)]
        return "", chat_history
    
    with gr.Blocks(title="AI Đánh Giá Xe Hơi", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🚗 AI Đánh Giá Cảm Xúc & Rating Xe Hơi
        
        Nhập bình luận về xe hơi, AI sẽ phân tích và đề xuất rating.
        """)
        
        chatbot = gr.Chatbot(height=400, label="Cuộc trò chuyện")
        
        with gr.Row():
            msg = gr.Textbox(
                placeholder="Nhập bình luận về xe...",
                label="Bình luận",
                lines=2,
                scale=4
            )
            submit_btn = gr.Button("Gửi", variant="primary", scale=1)
        
        clear_btn = gr.ClearButton([msg, chatbot], value="Xóa")
        
        gr.Examples(
            examples=[
                ["This car is amazing! Great fuel efficiency and smooth ride."],
                ["The service was terrible, waited 3 hours for oil change."],
                ["Average car, nothing special but gets the job done."],
                ["Love the interior design, but the price is too high."],
                ["Worst purchase ever! Engine problems after 2 months."],
                ["Perfect family car, spacious and comfortable."]
            ],
            inputs=msg,
            label="Ví dụ"
        )
        
        msg.submit(predict_sentiment, [msg, chatbot], [msg, chatbot])
        submit_btn.click(predict_sentiment, [msg, chatbot], [msg, chatbot])
    
    return demo

def main():
    print("===== AI ĐÁNH GIÁ XE HƠI =====\n")
    
    if os.path.exists(MODEL_PATH):
        print(f"Tìm thấy model: {MODEL_PATH}")
        use_existing = input("Sử dụng model này? (y/n): ").lower()
        
        if use_existing == 'y':
            model = joblib.load(MODEL_PATH)
            print("✓ Loaded model!")
        else:
            df = load_sample_data()
            model = train_model(df)
    else:
        df = load_sample_data()
        model = train_model(df)
    
    print("\n===== KHỞI ĐỘNG CHATBOX =====")
    demo = create_chatbox(model)
    print("✓ Chatbox sẵn sàng!")
    print("🌐 Mở trình duyệt tại: http://127.0.0.1:7860")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)

if __name__ == "__main__":
    main()
