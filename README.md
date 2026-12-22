# GenAI Chatbot API

A FastAPI backend for an LLM chatbot, running a local model with Ollama.

## Features
- Chat endpoint with per-session conversation memory
- Streaming replies over SSE (Server-Sent Events)
- Structured job-posting extraction with Pydantic validation

## Tech stack
Python, FastAPI, Pydantic, Ollama (llama3.2:3b)

## Run locally
1. Install Ollama and run `ollama pull llama3.2:3b`
2. Create and activate a virtual environment
3. `pip install -r requirements.txt`
4. `uvicorn app.main:app --reload`
5. Open http://127.0.0.1:8000/docs

## Project structure
- `app/` is the API code (routes, schemas, config)
- `steps/` is my step-by-step learning scripts

## Roadmap
Redis memory, Docker, CI/CD, AWS deployment, React front end