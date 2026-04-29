"""
phase3/llm_config.py – Ollama LLM initialisation & model selection
"""
import subprocess
import requests

PREFERRED_MODELS = ["llama3.2", "mistral", "gemma2"]

def check_ollama_connection() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

def list_available_models() -> list[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            return [m["name"].split(":")[0] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []

def get_best_model() -> str | None:
    available = list_available_models()
    for pref in PREFERRED_MODELS:
        if pref in available:
            return pref
    return available[0] if available else None

def get_llm(model_name: str | None = None, temperature: float = 0.1):
    """Return a LangChain Ollama LLM, or None if unavailable."""
    try:
        model = model_name or get_best_model() or "llama3.2"
        try:
            from langchain_ollama import OllamaLLM
            return OllamaLLM(model=model, temperature=temperature)
        except Exception:
            from langchain_community.llms import Ollama
            return Ollama(model=model, temperature=temperature)
    except Exception:
        return None
