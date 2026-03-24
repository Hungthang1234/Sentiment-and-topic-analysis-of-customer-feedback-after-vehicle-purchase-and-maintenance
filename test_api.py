import requests
import json

url = "http://localhost:8000/api/predict"
text = "The service was terrible, waited 3 hours for oil change."

response = requests.post(url, json={"text": text})
result = response.json()

print(f"Text: {text}")
print(f"\nAPI Response:")
print(json.dumps(result, indent=2, ensure_ascii=False))
print(f"\n➜ Sentiment: {result['sentiment'].upper()}")
print(f"➜ Rating: {result['rating']}")
