from __future__ import annotations

import os
import time
import uuid
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from serving.runtime import TinyTransformerRuntime


MODEL_ID = os.getenv("MODEL_ID", "tiny-transformer-local")
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "checkpoints/tiny_transformer.pt")
API_KEY = os.getenv("API_KEY", "")

app = FastAPI(title="Mini Transformer OpenAI-Compatible API")
runtime: TinyTransformerRuntime | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] | str
    content: str | list[Any] | None = ""


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    temperature: float = 0.9
    max_tokens: int | None = Field(default=120, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str | list[str] = ""
    temperature: float = 0.9
    max_tokens: int = Field(default=120, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False


def check_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """OpenAI-style Bearer auth. If API_KEY is empty, auth is disabled for local dev."""
    if not API_KEY:
        return

    bearer = f"Bearer {API_KEY}"
    if authorization == bearer or x_api_key == API_KEY:
        return

    raise HTTPException(status_code=401, detail="Invalid API key")


def get_runtime() -> TinyTransformerRuntime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="Model runtime is not ready")
    return runtime


def normalize_content(content: str | list[Any] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    # Basic compatibility with OpenAI content parts.
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
    return "".join(parts)


def messages_to_prompt(messages: list[ChatMessage]) -> str:
    chunks: list[str] = []
    for message in messages:
        role = message.role or "user"
        content = normalize_content(message.content)
        chunks.append(f"[{role}]\n{content}\n")
    chunks.append("[assistant]\n")
    return "\n".join(chunks)


def usage(prompt_chars: int, completion_chars: int) -> dict[str, int]:
    # This model is character-level, so these are approximate token counts.
    return {
        "prompt_tokens": prompt_chars,
        "completion_tokens": completion_chars,
        "total_tokens": prompt_chars + completion_chars,
    }


@app.on_event("startup")
def startup() -> None:
    global runtime
    runtime = TinyTransformerRuntime(CHECKPOINT_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.get("/v1/models", dependencies=[Depends(check_auth)])
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "mini-transformer",
            }
        ],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(check_auth)])
def chat_completions(
    request: ChatCompletionRequest,
    rt: TinyTransformerRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    if request.stream:
        raise HTTPException(status_code=400, detail="stream=true is not supported yet")
    if request.model != MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")

    max_tokens = request.max_completion_tokens or request.max_tokens or 120
    prompt = messages_to_prompt(request.messages)
    result = rt.generate_text(
        prompt=prompt,
        max_new_tokens=max_tokens,
        temperature=request.temperature,
        stop=request.stop,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["text"],
                },
                "finish_reason": result["finish_reason"],
            }
        ],
        "usage": usage(result["prompt_chars"], result["completion_chars"]),
    }


@app.post("/v1/completions", dependencies=[Depends(check_auth)])
def completions(
    request: CompletionRequest,
    rt: TinyTransformerRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    if request.stream:
        raise HTTPException(status_code=400, detail="stream=true is not supported yet")
    if request.model != MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")

    prompt = request.prompt[0] if isinstance(request.prompt, list) else request.prompt
    result = rt.generate_text(
        prompt=prompt,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        stop=request.stop,
    )

    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "text": result["text"],
                "index": 0,
                "logprobs": None,
                "finish_reason": result["finish_reason"],
            }
        ],
        "usage": usage(result["prompt_chars"], result["completion_chars"]),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
