import os

import requests


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def test_health():
    response = requests.get(f"{API_BASE_URL}/health", timeout=10)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
