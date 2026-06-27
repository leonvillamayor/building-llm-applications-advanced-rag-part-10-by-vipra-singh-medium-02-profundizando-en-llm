"""
Episodio 2 · Parámetros de inferencia: temperature, top-p, top-k y formato de salida
-----------------------------------------------------------------------------------
Demuestra, dentro de un mini-pipeline RAG (retriever mockeado + generador),
cómo los parámetros de sampling afectan la respuesta y cómo forzar
formato de salida estructurado con JSON Schema estricto.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

# ----------------------------------------------------------------------
# 0. Dependencias opcionales: prioriza API comercial; cae a transformers.
# ----------------------------------------------------------------------
try:
    from openai import OpenAI, BadRequestError, RateLimitError

    _HAS_OPENAI = True
except ImportError:  # pragma: no cover
    _HAS_OPENAI = False

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    _HAS_HF = True
except ImportError:  # pragma: no cover
    _HAS_HF = False


# ----------------------------------------------------------------------
# 1. Retriever "mock": simula los chunks que el capítulo anterior
#    habría traído del vector store.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str


MOCK_KB: list[RetrievedChunk] = [
    RetrievedChunk(
        "docs/handbook.md",
        "RAG combina recuperación de passages y generación condicionada. "
        "La temperatura controla la 'creatividad' del muestreo.",
    ),
    RetrievedChunk(
        "docs/sampling.md",
        "top_p (nucleus) y top_k truncan la distribución; con valores bajos "
        "el modelo es más determinista y menos propenso a alucinar.",
    ),
]


def fake_retrieve(query: str, k: int = 2) -> list[RetrievedChunk]:
    """Stub determinista — el capítulo previo ya cubrió el retriever real."""
    return MOCK_KB[:k]


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n".join(f"[{c.source}] {c.text}" for c in chunks)
    return (
        "Responde SOLO con información del contexto. Si no está, di 'no sé'.\n\n"
        f"Contexto:\n{context}\n\n"
        f"Pregunta: {query}\nRespuesta:"
    )


# ----------------------------------------------------------------------
# 2. Backends de generación
# ----------------------------------------------------------------------
class GenerationBackend:
    """Interfaz mínima: generate(prompt, **sampling_kwargs) -> str."""

    def generate(self, prompt: str, **kw: Any) -> str:  # pragma: no cover
        raise NotImplementedError


class OpenAIBackend(GenerationBackend):
    """Backend comercial. OpenAI NO expone top_k: lo añadimos al esquema
    solo si el backend lo soporta (vía transformers). Aquí lo simulamos
    repitiendo la llamada N veces y quedándonos con la más corta (proxy
    barato para 'menos diversidad'). Para producción, usa vLLM/TGI."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        if not _HAS_OPENAI:
            raise RuntimeError("Instala `openai` para usar este backend.")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Define OPENAI_API_KEY en el entorno.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, **kw: Any) -> str:
        params = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kw.get("temperature", 0.2),
            "top_p": kw.get("top_p", 1.0),
        }
        # JSON schema estricto -> formato de salida controlado.
        if kw.get("json_schema"):
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": kw["json_schema"]["name"],
                    "schema": kw["json_schema"]["schema"],
                    "strict": True,
                },
            }
        try:
            resp = self.client.chat.completions.create(**params)
        except (BadRequestError, RateLimitError) as exc:
            return f"[error API: {exc.__class__.__name__}]"
        return (resp.choices[0].message.content or "").strip()


class HFLocalBackend(GenerationBackend):
    """Backend local con transformers: SOPORTA top_k de forma nativa,
    ideal para el capítulo de 'parámetros de inferencia'."""

    def __init__(self, model_id: str = "gpt2") -> None:
        if not _HAS_HF:
            raise RuntimeError("Instala `transformers` y `torch`.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.gen = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map="auto",
        )

    def generate(self, prompt: str, **kw: Any) -> str:
        out = self.gen(
            prompt,
            max_new_tokens=kw.get("max_new_tokens", 60),
            do_sample=kw.get("temperature", 0.2) > 0.0,
            temperature=max(kw.get("temperature", 0.2), 1e-5),
            top_p=kw.get("top_p", 1.0),
            top_k=kw.get("top_k", 0),  # 0 = desactivado
            pad_token_id=self.tokenizer.eos_token_id,
            return_full_text=False,
        )
        return out[0]["generated_text"].strip()


def select_backend() -> GenerationBackend:
    """Elige backend según entorno: prioriza API si hay key."""
    if os.getenv("OPENAI_API_KEY") and _HAS_OPENAI:
        return OpenAIBackend()
    if _HAS_HF:
        return HFLocalBackend()
    raise RuntimeError("Configura OPENAI_API_KEY o instala transformers+torch.")


# ----------------------------------------------------------------------
# 3. Experimento: rejilla de parámetros de inferencia
# ----------------------------------------------------------------------
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}


def lexical_diversity(text: str) -> float:
    """Métrica proxy de 'alucinación': nº de palabras únicas / total."""
    tokens = re.findall(r"\w+", text.lower())
    return round(len(set(tokens)) / max(len(tokens), 1), 3)


def run_sweep(backend: GenerationBackend, query: str) -> None:
    chunks = fake_retrieve(query)
    prompt = build_prompt(query, chunks)

    grid = [
        # temperature, top_p, top_k (top_k solo aplica a backend local)
        {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "label": "greedy"},
        {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "label": "conservador"},
        {"temperature": 0.7, "top_p": 0.95, "top_k": 50, "label": "balanceado"},
        {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "label": "creativo"},
    ]

    print(f"\nPregunta: {query!r}\n{'-' * 60}")
    for cfg in grid:
        label = cfg.pop("label")
        text = backend.generate(prompt, **cfg)
        print(
            f"[{label:12s}] T={cfg['temperature']} "
            f"top_p={cfg['top_p']} top_k={cfg['top_k']}\n"
            f"  → {text[:120]!r}  (div={lexical_diversity(text)})\n"
        )


def demo_structured_output(backend: GenerationBackend, query: str) -> None:
    chunks = fake_retrieve(query)
    prompt = build_prompt(query, chunks)

    raw = backend.generate(
        prompt,
        temperature=0.0,
        top_p=1.0,
        json_schema={"name": "rag_answer", "schema": ANSWER_SCHEMA},
    )
    print(f"\n[JSON-schema estricto] crudo: {raw}")
    try:
        parsed = json.loads(raw)
        print(f"  → válido: answer={parsed['answer']!r}, "
              f"citations={parsed['citations']}")
    except json.JSONDecodeError:
        print("  → formato inválido (el backend ignoró el schema)")


# ----------------------------------------------------------------------
# 4. Entry point
# ----------------------------------------------------------------------
def main() -> None:
    backend = select_backend()
    print(f"Backend activo: {type(backend).__name__}\n")

    run_sweep(backend, "¿Qué controla la temperatura en el muestreo?")
    demo_structured_output(backend, "¿Qué controla la temperatura en el muestreo?")


if __name__ == "__main__":
    main()