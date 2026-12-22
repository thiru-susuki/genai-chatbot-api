import json

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.config import CHAT_SYSTEM_PROMPT, EXTRACT_SYSTEM_PROMPT, MODEL, OLLAMA_HOST
from app.schemas import ChatRequest, ChatResponse, ExtractRequest, JobInfo

app = FastAPI(title="GenAI Chatbot API")
client = ollama.Client(host=OLLAMA_HOST)
@app.get("/")
def home():
    return {"message": "GenAI Chatbot API is running!"}
sessions: dict[str, list[dict]] = {}


def get_history(session_id: str) -> list[dict]:
    if session_id not in sessions:
        sessions[session_id] = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
    return sessions[session_id]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    history = get_history(request.session_id)
    history.append({"role": "user", "content": request.message})

    response = client.chat(model=MODEL, messages=history)
    reply = response["message"]["content"]

    history.append({"role": "assistant", "content": reply})
    return ChatResponse(reply=reply)


def token_stream(session_id: str, message: str):
    history = get_history(session_id)
    history.append({"role": "user", "content": message})

    stream = client.chat(model=MODEL, messages=history, stream=True)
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
