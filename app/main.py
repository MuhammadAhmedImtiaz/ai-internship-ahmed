from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from app.models import (
    SentimentRequest, SentimentResponse,
    SummarizeRequest, SummarizeResponse,
    GenerateRequest, GenerateResponse,
    HealthResponse
)
from app.pipelines import ModelRegistry

registry = ModelRegistry.get_instance()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up models on startup
    registry.load_all_models()
    yield

app = FastAPI(
    title="Production LLM Inference Microservice",
    version="1.0.0",
    description="High-performance asynchronous inference API for NLP multi-task workloads",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/healthz", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": ["distilbert-sentiment", "t5-summarizer", "distilgpt2-generator"]
    }

@app.post("/api/v1/sentiment", response_model=SentimentResponse)
async def sentiment_endpoint(payload: SentimentRequest):
    try:
        label, score, latency = registry.analyze_sentiment(payload.text)
        return SentimentResponse(label=label, confidence=score, latency_ms=latency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sentiment inference error: {str(e)}")

@app.post("/api/v1/summarize", response_model=SummarizeResponse)
async def summarize_endpoint(payload: SummarizeRequest):
    try:
        summary, latency = registry.summarize_text(payload.text, payload.max_length, payload.min_length)
        return SummarizeResponse(summary=summary, latency_ms=latency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization error: {str(e)}")

@app.post("/api/v1/generate", response_model=GenerateResponse)
async def generate_endpoint(payload: GenerateRequest):
    try:
        text, tokens, latency = registry.generate_text(
            payload.prompt,
            payload.max_new_tokens,
            payload.temperature,
            payload.top_p,
            payload.top_k,
            payload.do_sample
        )
        return GenerateResponse(generated_text=text, tokens_generated=tokens, latency_ms=latency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text generation error: {str(e)}")