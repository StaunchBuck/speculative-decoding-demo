from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

from speculative import run_speculative_decoding

app = FastAPI(title="Speculative Decoding Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend
app.mount("/static", StaticFiles(directory="../frontend"), name="static")


@app.get("/")
def root():
    return FileResponse("../frontend/index.html")


class RunRequest(BaseModel):
    prompt: str
    k: int = 4
    threshold: float = 0.5
    max_steps: int = 6


@app.post("/api/run")
def run(req: RunRequest):
    result = run_speculative_decoding(
        prompt=req.prompt,
        k=req.k,
        threshold=req.threshold,
        max_steps=req.max_steps,
    )
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "draft_model": "claude-haiku-4-5", "target_model": "claude-sonnet-4-5"}

if __name__ == "__main__":
    run();
