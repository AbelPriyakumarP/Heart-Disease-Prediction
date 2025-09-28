import requests, json

API = "http://localhost:8000"

def test_health():
    r = requests.get(f"{API}/health", timeout=3)
    assert r.status_code == 200

def test_predict_example():
    payload = {
        "features": {
            "age": 56, "sex": 1, "cp": 2, "trtbps": 140, "chol": 250,
            "fbs": 0, "restecg": 1, "thalachh": 130, "exng": 0,
            "oldpeak": 1.2, "slp": 1, "caa": 0, "thall": 2
        }
    }
    r = requests.post(f"{API}/predict", json=payload, timeout=5)
    assert r.status_code == 200
