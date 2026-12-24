import json

import pytest
from fastapi.testclient import TestClient

from app import main

api = TestClient(main.app)


class FakeRedis:
    def __init__(self):
        self.data = {}

    def lrange(self, key, start, end):
        return list(self.data.get(key, []))

    def rpush(self, key, value):
        self.data.setdefault(key, []).append(value)

    def expire(self, key, seconds):
        pass

    def delete(self, key):
        self.data.pop(key, None)


class FakeOllama:
    def __init__(self):
        self.calls = []

    def chat(self, model, messages, stream=False, **kwargs):
        self.calls.append(list(messages))
        return {"message": {"content": "Hello Thirisha"}}


@pytest.fixture
def fakes(monkeypatch):
    fake_redis = FakeRedis()
    fake_ollama = FakeOllama()
    monkeypatch.setattr(main, "r", fake_redis)
    monkeypatch.setattr(main, "client", fake_ollama)
    return fake_redis, fake_ollama


def test_chat_happy_path(fakes):
    fake_redis, fake_ollama = fakes
    response = api.post("/chat", json={"session_id": "s1", "message": "Hi"})
    assert response.status_code == 200
    assert response.json() == {"reply": "Hello Thirisha"}

    saved = [json.loads(item) for item in fake_redis.data["chat:s1"]]
    assert [m["role"] for m in saved] == ["system", "user", "assistant"]


def test_second_message_sends_full_history(fakes):
    fake_redis, fake_ollama = fakes
    api.post("/chat", json={"session_id": "s1", "message": "My name is Thirisha"})
    api.post("/chat", json={"session_id": "s1", "message": "What is my name?"})

    sent_to_model = fake_ollama.calls[1]
    assert len(sent_to_model) == 4
    assert sent_to_model[1]["content"] == "My name is Thirisha"


def test_unknown_session_returns_404(fakes):
    response = api.get("/sessions/does-not-exist")
    assert response.status_code == 404


def test_delete_session(fakes):
    fake_redis, fake_ollama = fakes
    api.post("/chat", json={"session_id": "s1", "message": "Hi"})
    api.delete("/sessions/s1")
    assert "chat:s1" not in fake_redis.data


#A fixture is a function that prepares the required resources before a test case runs.
#Monkeypatch temporarily replaces an existing object or variable with another object during testing.
#I use monkeypatch to replace the Redis and Ollama clients with in-memory fakes during tests. That lets me test my endpoint logic quickly, without external services, including on CI where neither exists.