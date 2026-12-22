import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import ollama

MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "You are a friendly tutor who explains things in simple words, in at most three sentences."

app = FastAPI(title="GenAI Chatbot API")
@app.get("/")
def home():
    return {"message": "GenAI Chatbot API is running!"}

# session_id -> list of messages
sessions: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str


def get_history(session_id: str) -> list[dict]:
    if session_id not in sessions:
        sessions[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return sessions[session_id]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    history = get_history(request.session_id)
    history.append({"role": "user", "content": request.message})

    response = ollama.chat(model=MODEL, messages=history)
    reply = response["message"]["content"]

    history.append({"role": "assistant", "content": reply})
    return ChatResponse(reply=reply)


def token_stream(session_id: str, message: str):
    history = get_history(session_id)
    history.append({"role": "user", "content": message})

    stream = ollama.chat(model=MODEL, messages=history, stream=True)
    reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        reply += piece
        yield f"data: {json.dumps({'token': piece})}\n\n"

    history.append({"role": "assistant", "content": reply})
    yield "data: [DONE]\n\n"


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    return StreamingResponse(
        token_stream(request.session_id, request.message),
        media_type="text/event-stream",
    )


@app.get("/sessions/{session_id}")
def read_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": sessions[session_id]}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    sessions.pop(session_id, None)
    return {"deleted": session_id}