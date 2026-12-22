import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import ollama

MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "You are a friendly tutor who explains things in simple words, in at most three sentences."

app = FastAPI(title="GenAI Chatbot API")
@app.get("/")
def home():
    return {"message": "GenAI Chatbot API is running!"}


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request.message},
        ],
    )
    return ChatResponse(reply=response["message"]["content"])


def token_stream(message: str):
    stream = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        stream=True,
    )
    for chunk in stream:
        piece = chunk["message"]["content"]
        yield f"data: {json.dumps({'token': piece})}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    return StreamingResponse(
        token_stream(request.message),
        media_type="text/event-stream",
    )