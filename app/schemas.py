from pydantic import BaseModel,Field


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str


class ExtractRequest(BaseModel):
    text: str


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20000)


class JobInfo(BaseModel):
    job_title: str
    company: str
    min_experience_years: int
    max_experience_years: int
    required_skills: list[str]
    nice_to_have_skills: list[str]
    responsibilities: list[str]