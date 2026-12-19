"""Local chat model: Qwen2.5-7B-Instruct (GGUF, Q4_K_M) via llama.cpp, wrapped as a LangChain chat model."""

from __future__ import annotations

import os
from pathlib import Path


def make_chat_model(model_path: Path, n_ctx: int = 8192, max_tokens: int = 384, seed: int = 0):
    from langchain_community.chat_models import ChatLlamaCpp

    return ChatLlamaCpp(model_path=str(model_path), n_ctx=n_ctx, n_gpu_layers=int(os.environ.get("LLMSEC_N_GPU_LAYERS", "-1")), n_batch=512,
                        temperature=0.0, max_tokens=max_tokens, seed=seed, verbose=False)
