"""
Simple web interface để test sentiment model
Không cần Gradio, chỉ dùng HTML + Python backend đơn giản
"""
import os
import re
import joblib
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.parse
import webbrowser
import threading
from training_logger import get_latest_training_info

# Lấy đường dẫn thư mục hiện tại
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")

# Load model
print("Loading model...")
if not os.path.exists(MODEL_PATH):
    print(f"Lỗi: Không tìm thấy model tại {MODEL_PATH}")
    print("Vui lòng chạy train_model.py trước!")
    exit(1)

model = joblib.load(MODEL_PATH)
print("✓ Model loaded successfully!")

def normalize_text(s):
    """Chuẩn hóa text"""
    if not isinstance(s, str):
        s = "" if not s else str(s)
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def sentiment_to_rating(sent):
    """Chuyển sentiment thành rating"""
    mapping = {
        'positive': '4-5 ⭐ (Tích cực)',
        'neutral': '3 ⭐ (Trung lập)', 
        'negative': '1-2 ⭐ (Tiêu cực)'
    }
    return mapping.get(sent, '—')

def predict_sentiment(text):
    """Dự đoán sentiment từ text"""
    clean_text = normalize_text(text)
    pred = model.predict([clean_text])[0]
    
    try:
        probs = model.predict_proba([clean_text])[0]
        labels = model.classes_
        prob_dict = {lbl: float(p) for lbl, p in zip(labels, probs)}
    except:
        prob_dict = {}
    
    return {
        'sentiment': pred,
        'rating': sentiment_to_rating(pred),
        'probabilities': prob_dict
    }

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Đánh Giá Xe Hơi</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 800px;
            width: 100%;
            padding: 40px;
        }
        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        .input-section {
            margin-bottom: 30px;
        }
        label {
            display: block;
            margin-bottom: 10px;
            color: #333;
            font-weight: 600;
        }
        textarea {
            width: 100%;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 16px;
            resize: vertical;
            min-height: 120px;
            font-family: inherit;
            transition: border-color 0.3s;
        }
        textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        button {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
        }
        button:active {
            transform: translateY(0);
        }
        .result {
            margin-top: 30px;
            padding: 25px;
            background: #f8f9fa;
            border-radius: 10px;
            display: none;
        }
        .result.show {
            display: block;
            animation: slideIn 0.5s ease;
        }
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .result-item {
            margin-bottom: 15px;
        }
        .result-label {
            font-weight: 600;
            color: #555;
            margin-bottom: 5px;
        }
        .result-value {
            font-size: 1.2em;
            color: #333;
        }
        .sentiment-positive { color: #28a745; }
        .sentiment-neutral { color: #ffc107; }
        .sentiment-negative { color: #dc3545; }
        .prob-bars {
            margin-top: 10px;
        }
        .prob-bar {
            margin-bottom: 8px;
        }
        .prob-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 3px;
            font-size: 0.9em;
        }
        .prob-track {
            height: 8px;
            background: #e0e0e0;
            border-radius: 4px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.5s ease;
        }
        .examples {
            margin-top: 30px;
            padding: 20px;
            background: #f0f7ff;
            border-radius: 10px;
        }
        .examples h3 {
            color: #667eea;
            margin-bottom: 15px;
        }
        .example-item {
            padding: 10px;
            margin-bottom: 8px;
            background: white;
            border-radius: 5px;
            cursor: pointer;
            transition: background 0.2s;
            font-size: 0.95em;
        }
        .example-item:hover {
            background: #e8f0ff;
        }
        .loading {
            display: none;
            text-align: center;
            margin-top: 20px;
        }
        .loading.show {
            display: block;
        }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 AI Đánh Giá Xe Hơi</h1>
        <p class="subtitle">Phân tích cảm xúc và đề xuất rating cho bình luận về xe</p>
        
        <!-- Model Info Section -->
        <div id="modelInfo" style="background: #f0f7ff; padding: 15px; border-radius: 10px; margin-bottom: 20px; font-size: 0.9em;">
            <div style="font-weight: 600; color: #667eea; margin-bottom: 8px;">📊 Thông tin Model</div>
            <div id="modelInfoContent" style="color: #555;">Đang tải...</div>
        </div>
        
        <div class="input-section">
            <label for="reviewText">Nhập bình luận của bạn:</label>
            <textarea id="reviewText" placeholder="Ví dụ: This car is amazing! Great fuel efficiency and smooth ride..."></textarea>
            <button onclick="analyzeSentiment()">Phân Tích</button>
        </div>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Đang phân tích...</p>
        </div>
        
        <div class="result" id="result">
            <div class="result-item">
                <div class="result-label">Cảm xúc:</div>
                <div class="result-value" id="sentiment"></div>
            </div>
            <div class="result-item">
                <div class="result-label">Đánh giá dự kiến:</div>
                <div class="result-value" id="rating"></div>
            </div>
            <div class="result-item">
                <div class="result-label">Độ tin cậy:</div>
                <div class="prob-bars" id="probBars"></div>
            </div>
        </div>
        
        <div class="examples">
            <h3>Ví dụ mẫu:</h3>
            <div class="example-item" onclick="fillExample(this)">
                This car is amazing! Great fuel efficiency and smooth ride.
            </div>
            <div class="example-item" onclick="fillExample(this)">
                The service was terrible, waited 3 hours for oil change.
            </div>
            <div class="example-item" onclick="fillExample(this)">
                Average car, nothing special but gets the job done.
            </div>
            <div class="example-item" onclick="fillExample(this)">
                Love the interior design, but the price is too high.
            </div>
            <div class="example-item" onclick="fillExample(this)">
                Worst purchase ever! Engine problems after 2 months.
            </div>
        </div>
    </div>
    
    <script>
        // Load model info khi trang load
        async function loadModelInfo() {
            try {
                const response = await fetch('/api/model-info');
                const data = await response.json();
                
                if (data && data.total_samples) {
                    const info = `
                        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;">
                            <div><strong>Tổng mẫu:</strong> ${data.total_samples.toLocaleString()}</div>
                            <div><strong>F1-Score:</strong> ${(data.models.LogisticRegression.f1_macro * 100).toFixed(1)}%</div>
                            <div><strong>Train:</strong> ${data.train_samples.toLocaleString()} samples</div>
                            <div><strong>Test:</strong> ${data.test_samples.toLocaleString()} samples</div>
                            <div><strong>Hãng xe:</strong> ${data.num_files} brands</div>
                            <div><strong>Cập nhật:</strong> ${data.timestamp}</div>
                        </div>
                    `;
                    document.getElementById('modelInfoContent').innerHTML = info;
                } else {
                    document.getElementById('modelInfoContent').innerHTML = 'Model đã được load';
                }
            } catch (error) {
                document.getElementById('modelInfoContent').innerHTML = 'Không thể tải thông tin model';
            }
        }
        
        // Load khi trang load
        window.addEventListener('DOMContentLoaded', loadModelInfo);
        
        function fillExample(element) {
            document.getElementById('reviewText').value = element.textContent.trim();
        }
        
        async function analyzeSentiment() {
            const text = document.getElementById('reviewText').value.trim();
            if (!text) {
                alert('Vui lòng nhập bình luận!');
                return;
            }
            
            document.getElementById('loading').classList.add('show');
            document.getElementById('result').classList.remove('show');
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ text: text })
                });
                
                const data = await response.json();
                
                // Hiển thị sentiment
                const sentimentEl = document.getElementById('sentiment');
                sentimentEl.textContent = data.sentiment.toUpperCase();
                sentimentEl.className = 'result-value sentiment-' + data.sentiment;
                
                // Hiển thị rating
                document.getElementById('rating').textContent = data.rating;
                
                // Hiển thị probability bars
                const probBars = document.getElementById('probBars');
                probBars.innerHTML = '';
                
                for (const [label, prob] of Object.entries(data.probabilities)) {
                    const barHtml = `
                        <div class="prob-bar">
                            <div class="prob-label">
                                <span>${label}</span>
                                <span>${(prob * 100).toFixed(1)}%</span>
                            </div>
                            <div class="prob-track">
                                <div class="prob-fill" style="width: ${prob * 100}%"></div>
                            </div>
                        </div>
                    `;
                    probBars.innerHTML += barHtml;
                }
                
                document.getElementById('result').classList.add('show');
            } catch (error) {
                alert('Lỗi khi phân tích: ' + error.message);
            } finally {
                document.getElementById('loading').classList.remove('show');
            }
        }
        
        // Enter để submit
        document.getElementById('reviewText').addEventListener('keydown', function(e) {
            if (e.ctrlKey && e.key === 'Enter') {
                analyzeSentiment();
            }
        });
    </script>
</body>
</html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Parse URL to ignore query parameters
        path = self.path.split('?')[0]
        
        if path == '/' or path == '':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode('utf-8'))
        elif path == '/api/model-info':
            # API để lấy thông tin model
            self.send_response(200)
            self.send_header('Content-type', 'application/json; charset=utf-8')
            self.end_headers()
            
            info = get_latest_training_info()
            if info:
                self.wfile.write(json.dumps(info, ensure_ascii=False).encode('utf-8'))
            else:
                self.wfile.write(json.dumps({'error': 'No training info available'}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/api/predict':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                text = data.get('text', '')
                
                if not text:
                    self.send_response(400)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': 'No text provided'}).encode())
                    return
                
                result = predict_sentiment(text)
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json; charset=utf-8')
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))
            
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        # Custom logging
        print(f"[{self.address_string()}] {format % args}")

def run_server(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, RequestHandler)
    url = f"http://localhost:{port}"
    
    print(f"\n✓ Server đang chạy tại: {url}")
    print("📝 Trình duyệt sẽ tự động mở sau 2 giây...")
    print("⌨️  Nhấn Ctrl+C để dừng server\n")
    
    # Tự động mở trình duyệt sau 2 giây
    def open_browser():
        try:
            import time
            time.sleep(2)
            webbrowser.open(url)
        except Exception as e:
            print(f"Không thể mở trình duyệt tự động: {e}")
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\n✓ Server đã dừng")
        httpd.shutdown()

if __name__ == "__main__":
    run_server(8000)
