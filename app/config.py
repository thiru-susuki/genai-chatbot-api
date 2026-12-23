import os

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SESSION_TTL_SECONDS = 24 * 60 * 60  # chats expire after 24 hours of no activity
MODEL = "llama3.2:3b"

CHAT_SYSTEM_PROMPT = "You are a friendly tutor who explains things in simple words, in at most three sentences."

EXTRACT_SYSTEM_PROMPT = (
    "You extract information from job postings. "
    "Use only what the text says and never invent facts. "
    "If a value is missing, use an empty string, an empty list, or 0. "
    "Put skills the posting calls required in required_skills, and skills "
    "it calls a plus or preferred in nice_to_have_skills. "
    "For a range like 2-3 years, use 2 as min and 3 as max."
)