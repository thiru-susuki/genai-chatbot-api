import json

import ollama
import redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.config import (
    CHAT_SYSTEM_PROMPT,
    EXTRACT_SYSTEM_PROMPT,
    MODEL,
    OLLAMA_HOST,
    REDIS_URL,
    SESSION_TTL_SECONDS,
)
from app.schemas import ChatRequest, ChatResponse, ExtractRequest, JobInfo

app = FastAPI(title="GenAI Chatbot API")
client = ollama.Client(host=OLLAMA_HOST)
r = redis.Redis.from_url(REDIS_URL, decode_responses=True) #decode_responses=True makes Redis return normal Python strings instead of raw bytes.
@app.get("/")
def home():
    return {"message": "GenAI Chatbot API is running!"}
def history_key(session_id: str) -> str:
    return f"chat:{session_id}"


def load_history(session_id: str) -> list[dict]:
    items = r.lrange(history_key(session_id), 0, -1)
    if not items:
        return [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
    return [json.loads(item) for item in items]


def save_message(session_id: str, message: dict) -> None:
    key = history_key(session_id)
    r.rpush(key, json.dumps(message))
    r.expire(key, SESSION_TTL_SECONDS)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    history = load_history(request.session_id)
    if len(history) == 1:  # new session: save the system prompt first
        save_message(request.session_id, history[0])

    user_msg = {"role": "user", "content": request.message}
    history.append(user_msg)
    save_message(request.session_id, user_msg)

    response = client.chat(model=MODEL, messages=history)
    reply = response["message"]["content"]

    save_message(request.session_id, {"role": "assistant", "content": reply})
    return ChatResponse(reply=reply)


def token_stream(session_id: str, message: str):
    history = load_history(session_id)
    if len(history) == 1:
        save_message(session_id, history[0])

    user_msg = {"role": "user", "content": message}
    history.append(user_msg)
    save_message(session_id, user_msg)

    stream = client.chat(model=MODEL, messages=history, stream=True)
    reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        reply += piece
        yield f"data: {json.dumps({'token': piece})}\n\n"

    save_message(session_id, {"role": "assistant", "content": reply})
    yield "data: [DONE]\n\n"

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    return StreamingResponse(
        token_stream(request.session_id, request.message),
        media_type="text/event-stream",
    )


@app.get("/sessions/{session_id}")
def read_session(session_id: str):
    items = r.lrange(history_key(session_id), 0, -1)
    if not items:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": [json.loads(i) for i in items]}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    r.delete(history_key(session_id))
    return {"deleted": session_id}


@app.post("/extract/job", response_model=JobInfo)
def extract_job(request: ExtractRequest):
    response = client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": request.text},
        ],
        format=JobInfo.model_json_schema(),
        options={"temperature": 0, "num_ctx": 8192},
    )
    raw = response["message"]["content"]

    try:
        return JobInfo.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(
            status_code=502,
            detail="Model returned data that did not match the schema",
        )


        # here it has two things to append one is the message of the user, appends to the message history
        # and the next thing is the reply of the chat how it replies and wat it said in the previous conversation with that specific user
        # so it collects the specific user name or some info has session id along with list[str]: which holds all the messages the user giving to chatbot
        # stream=true --> make ollama send small chunks
        # reply+=piece -- collects the chunks into full answer
        # yield --> send one SSE event to the client immediately and then pauses
        # after the loop full reply is saved to history
        # streaming response --> tokenstream has no url so calling that returns yield and sends it to the client and tells the client it's SSE
        # sse--> server sent events
        # sse means server communicates with client continously and by giving the response in single HTTP connection
        # example here server refers to browser / chatbot UI asks a request to client which is fastapi here
        # fastapi asks llm which is llama model from ollama and it sends request as yields so that it returns to fastapi client and send backs to server thereby we can see the answer immediately instead of waiting for the buffering time actually
        # this is the most and important thing we need to be known on behalf of this SSE
        # the another important concept is websocket
        # websocket is both direction
        # as SSE refers to single way direction which happens in a single HTTP connection
        # but the websocket happens in two way both directions
        # How this websocket works we will learn it later
        # num_ctx: 8192 lets the model read about 8,000 tokens, which fits a long posting
