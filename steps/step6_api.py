from fastapi import FastAPI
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