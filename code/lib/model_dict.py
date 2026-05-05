"""
MODEL_DICT_LLMs — model registry.

Each entry:
    "model_key": {
        "model_id": "<local_path_or_hf_id>",   # path or HF ID to try first
        "hf_fallback": "<hf_id>",              # optional: used when local path is absent
        "cache_dir": CACHE_DIR_BASE,
    }

External users:
  - If the local path does not exist, load_model.py automatically falls through
    to `hf_fallback` (if present).
  - Entries with no hf_fallback require manually supplying model weights.

Local users (with weights on-disk):
  - Set the LOCAL_MODELS_DIR environment variable to override the path prefix,
    or edit the first argument of each _entry(...) call directly.
"""

import os

CACHE_DIR_BASE = os.environ.get("HF_CACHE_DIR", "./model_weights")


def _entry(local_path: str, hf_fallback: str = "") -> dict:
    """Build a model entry dict. If local_path does not exist, load_model.py
    will fall through to hf_fallback."""
    return {
        "model_id": local_path,
        "hf_fallback": hf_fallback,
        "cache_dir": CACHE_DIR_BASE,
    }


MODEL_DICT_LLMs = {
    ### ============================================================
    ### 25 core models (main experimental set)
    ### ============================================================

    # Public HF models (no local path required)
    "gpt2":             _entry("",     "openai-community/gpt2"),
    "gptj_6b":          _entry("",     "EleutherAI/gpt-j-6b"),
    "opt_6.7b":         _entry("",     "facebook/opt-6.7b"),
    "bloom_7b1":        _entry("",     "bigscience/bloom-7b1"),
    "falcon_7b":        _entry("",     "tiiuae/falcon-7b"),
    "mistral_7b_v03":   _entry("",     "mistralai/Mistral-7B-v0.3"),
    "llama2_13b":       _entry("",     "meta-llama/Llama-2-13b-hf"),

    # Models with HF fallback (set local_path if you have weights on disk)
    "llama3.1_8b":      _entry("",     "meta-llama/Llama-3.1-8B-Instruct"),
    "qwen2.5_0.5b":     _entry("",     "Qwen/Qwen2.5-0.5B"),
    "qwen2.5_7b":       _entry("",     "Qwen/Qwen2.5-7B-Instruct"),
    "qwen2_7b":         _entry("",     "Qwen/Qwen2-7B-Instruct"),
    "qwen3_0.6b":       _entry("",     "Qwen/Qwen3-0.6B"),
    "qwen3_1.7b":       _entry("",     "Qwen/Qwen3-1.7B"),
    "qwen3_4b":         _entry("",     "Qwen/Qwen3-4B"),
    "qwen3_8b":         _entry("",     "Qwen/Qwen3-8B"),
    "qwen3_14b":        _entry("",     "Qwen/Qwen3-14B"),
    "qwen3_32b":        _entry("",     "Qwen/Qwen3-32B"),
    "qwen1.5_14b":      _entry("",     "Qwen/Qwen1.5-14B"),
    "yi_9b":            _entry("",     "01-ai/Yi-1.5-9B-Chat"),
    "glm4_9b":          _entry("",     "THUDM/glm-4-9b-chat"),

    # Public HF models (confirmed public as of 2026-04)
    # glm-4-32b-chat is published at zai-org (THUDM migrated the repo there)
    "glm4_32b":         _entry("",     "zai-org/GLM-4-32B-0414"),
    "qwen3.5_9b":       _entry("",     "Qwen/Qwen3.5-9B"),
    "qwen3.5_27b":      _entry("",     "Qwen/Qwen3.5-27B"),
    "qwen3_30b_a3b":    _entry("",     "Qwen/Qwen3-30B-A3B"),
    "qwen3.5_35b_a3b":  _entry("",     "Qwen/Qwen3.5-35B-A3B"),

    ### ============================================================
    ### Legacy / auxiliary entries (kept for compatibility)
    ### ============================================================

    "llama2_7b":        _entry("",     "meta-llama/Llama-2-7b-hf"),
    "llama2_7b_chat":   _entry("",     "meta-llama/Llama-2-7b-chat-hf"),
    "mistral_7b":       _entry("",     "mistralai/Mistral-7B-v0.1"),
    "mistral_8b":       _entry("",     "mistralai/Ministral-8B-Instruct-2410"),
    "gemma3_12b":       _entry("",     "google/gemma-3-12b-it"),
    "hunyuan_7b":       _entry("",     "tencent/Hunyuan-7B-Instruct"),
    "deepseek_r1_7b":   _entry("",     "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
    "deepseek_coder_7b":_entry("",     "deepseek-ai/deepseek-coder-6.7b-instruct"),
    "glm4.7_flash":     _entry("",     ""),
    "deepseek_v3.1":    _entry("",     "deepseek-ai/DeepSeek-V3.1"),
    "gpt2_medium":      _entry("",     "gpt2-medium"),
    "gpt2_large":       _entry("",     "gpt2-large"),
    "gpt2_xl":          _entry("",     "gpt2-xl"),
    "bloom_7b":         _entry("",     "bigscience/bloom-7b1"),  # alias
    "opt_7b":           _entry("",     "facebook/opt-6.7b"),      # alias
    "opt_125m":         _entry("",     "facebook/opt-125m"),
    "pythia_7b":        _entry("",     "EleutherAI/pythia-6.9b"),
}


def resolve_model_id(key: str) -> str:
    """Return the model ID to use for loading:
      - If "model_id" is a local path that exists on disk, use it.
      - Otherwise, if "hf_fallback" is set, use the HuggingFace ID.
      - Otherwise return "model_id" as-is (load will fail with a clear error).
    """
    entry = MODEL_DICT_LLMs[key]
    mid = entry["model_id"]
    fallback = entry.get("hf_fallback", "")

    # Empty local path: fall through to HF immediately.
    if not mid:
        if fallback:
            return fallback
        raise ValueError(
            f"[model_dict] No local path and no hf_fallback for '{key}'. "
            f"Set a local path in model_dict.py or provide the HF repo ID."
        )

    # Absolute path: check existence before committing to it.
    if mid.startswith("/"):
        if os.path.isdir(mid):
            return mid
        if fallback:
            print(f"[model_dict] local path for '{key}' not found: {mid}")
            print(f"[model_dict] falling back to HuggingFace: {fallback}")
            return fallback
        print(f"[model_dict] WARNING: local path for '{key}' not found and no hf_fallback set.")
        print(f"[model_dict] Returning '{mid}' anyway; may fail at load time.")
        return mid

    # Not an absolute path (already a HF repo ID or relative path): use directly.
    return mid
