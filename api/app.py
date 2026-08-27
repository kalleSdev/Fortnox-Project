"""A small HTTP service that puts the classifier behind an endpoint.

The experiments were run as a batch script, which is fine for measuring accuracy
but not for anything that has to answer a request. This wraps the same
classification logic in FastAPI so it can be called one description at a time or
in small batches.

Two things are deliberate. Every code that comes back is checked against the
official SNI list before it leaves the service, and the response says whether the
check passed rather than quietly returning something that looks like a code. And
the division is returned alongside the full code, because the repeat runs showed
the model is far steadier about the division than about the last three digits.

Run it with:
    uvicorn api.app:app --reload
"""

import os
import time
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

from src.classify import (
    CandidateIndex,
    classify_row,
    load_sni_codes,
)

load_dotenv()

CODES_PATH = os.getenv("SNI_CODES_PATH", "data/sni_codes.csv")
MODEL = os.getenv("SNI_MODEL", "gpt-4o")
MAX_BATCH = 25

app = FastAPI(
    title="SNI classification",
    description="Assigns SNI 2025 industry codes to Swedish business descriptions.",
    version="1.0.0",
)


class ClassifyRequest(BaseModel):
    description: str = Field(..., min_length=3, max_length=8000,
                             examples=["snickeri målning samt monteringsarbeten"])
    strategy: str = Field("few_shot", pattern="^(zero_shot|few_shot|retrieval)$")


class BatchRequest(BaseModel):
    descriptions: List[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    strategy: str = Field("few_shot", pattern="^(zero_shot|few_shot|retrieval)$")


class Classification(BaseModel):
    sni_code: str
    division: str
    label: Optional[str] = Field(None, description="Official name of the code, if it exists")
    is_valid_sni: bool
    reasoning: str
    attempts: int
    latency_s: float


@lru_cache(maxsize=1)
def get_codes():
    if not os.path.exists(CODES_PATH):
        raise RuntimeError(f"SNI code list not found at {CODES_PATH}")
    return load_sni_codes(CODES_PATH)


@lru_cache(maxsize=1)
def get_index():
    """The retrieval index is built once and reused, it takes a moment to fit."""
    return CandidateIndex(get_codes())


@lru_cache(maxsize=1)
def get_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=api_key)


def run(description, strategy):
    codes = get_codes()
    index = get_index() if strategy == "retrieval" else None
    try:
        result = classify_row(
            get_client(), MODEL, 0.2, description, strategy, index, codes
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"model call failed: {error}")

    code = result["model_code"]
    return Classification(
        sni_code=code,
        division=code[:2],
        label=codes.get(code),
        is_valid_sni=bool(result["is_valid_sni"]),
        reasoning=result["explanation"],
        attempts=result["attempts"],
        latency_s=result["latency_s"],
    )


@app.get("/health")
def health():
    """Readiness check. Reports whether the code list and API key are in place."""
    try:
        codes = get_codes()
        codes_loaded = len(codes)
    except RuntimeError:
        codes_loaded = 0
    return {
        "status": "ok" if codes_loaded and os.getenv("OPENAI_API_KEY") else "not ready",
        "model": MODEL,
        "sni_codes_loaded": codes_loaded,
    }


@app.post("/classify", response_model=Classification)
def classify(request: ClassifyRequest):
    """Classify one business description."""
    return run(request.description, request.strategy)


@app.post("/classify/batch", response_model=List[Classification])
def classify_batch(request: BatchRequest):
    """Classify up to 25 descriptions in one call.

    Calls are made one after another rather than concurrently. The rate limit is
    the binding constraint on throughput, not the local loop.
    """
    started = time.perf_counter()
    results = [run(text, request.strategy) for text in request.descriptions]
    print(f"batch of {len(results)} in {time.perf_counter() - started:.1f}s")
    return results
