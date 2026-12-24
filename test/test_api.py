from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_requires_message():
    response = client.post("/chat", json={"session_id": "t1"})
    assert response.status_code == 422


def test_extract_rejects_too_short_text():
    response = client.post("/extract/job", json={"text": "hi"})
    assert response.status_code == 422


    # assert means "this must be true, otherwise fail the test".


    