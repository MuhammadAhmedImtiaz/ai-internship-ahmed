from pydantic import BaseModel, Field
from typing import Optional, List

class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Input text to analyze")

class SentimentResponse(BaseModel):
    label: str
    confidence: float
    latency_ms: float

class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=4000, description="Long-form text to summarize")
    max_length: Optional[int] = Field(60, ge=10, le=250)
    min_length: Optional[int] = Field(15, ge=5, le=100)

class SummarizeResponse(BaseModel):
    summary: str
    latency_ms: float

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    max_new_tokens: Optional[int] = Field(50, ge=5, le=200)
    temperature: Optional[float] = Field(0.7, ge=0.01, le=2.0)
    top_p: Optional[float] = Field(0.9, ge=0.1, le=1.0)
    top_k: Optional[int] = Field(50, ge=1, le=100)
    do_sample: Optional[bool] = Field(True)

class GenerateResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]