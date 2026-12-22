from pydantic import BaseModel
import ollama

MODEL = "llama3.2:3b"


class JobInfo(BaseModel):
    job_title: str
    company: str
    skills: list[str]
    experience_years: int


JOB_POSTING = """
Acme Tech is hiring a Generative AI Engineer in Chennai.
You will build RAG pipelines and agents using Python, LangGraph and FastAPI.
We expect at least 2 years of experience. Knowledge of Docker is a plus.
"""

response = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "You extract information from job postings. Use only what the text says. If something is missing, use an empty string or 0.",
        },
        {"role": "user", "content": JOB_POSTING},
    ],
    format=JobInfo.model_json_schema(), # to turn it out the normal class into JSON schema and force the output to follow that schema
    options={"temperature": 0},
)

raw = response["message"]["content"]
print("RAW TEXT FROM MODEL:")
print(raw)

job = JobInfo.model_validate_json(raw) #parses the text and check it against jobinfo
print("\nVALIDATED OBJECT:")
print(job)
print("Skills found:", job.skills)
print("Years + 1 =", job.experience_years + 1)