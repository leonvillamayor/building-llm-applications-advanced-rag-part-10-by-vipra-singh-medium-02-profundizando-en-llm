"""
Tokenización, vocabularios y cómo el LLM ve el texto
====================================================

Este script ilustra la unidad mínima que un LLM manipula: el **token**.

Mostramos dos perspectivas:
  1) Una "mini tokenizadora" hecha a mano (vocabulario toy) para entender
     el mapeo texto <-> IDs sin dependencias externas.
  2) El tokenizer real de Hugging Face (gpt2), que es subpalabra BPE.

El LLM nunca recibe caracteres ni palabras: recibe IDs enteros que apuntan
a un vocabulario fijo aprendido en el preentrenamiento.

Requisitos:
  pip install transformers
"""

from __future__ import annotations

from typing import List, Dict, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# 1) Mini tokenizer "toy" para entender el concepto (sin dependencias)
# ──────────────────────────────────────────────────────────────────────────────

class ToyTokenizer:
    """
    Tokenizador ilustrativo basado en palabras + tokens especiales.

    En la realidad, los LLM usan esquemas subpalabra (BPE, WordPiece, Unigram)
    para manejar vocabularios finitos (~30k–200k) frente a infinitas palabras.
    """

    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    def __init__(self, texts: List[str]) -> None:
        # Construimos un vocabulario simple: palabras en minúsculas + specials.
        vocab = {self.PAD, self.UNK, self.BOS, self.EOS}
        for t in texts:
            vocab.update(t.lower().split())

        # Asignamos IDs: los specials tienen IDs fijos y bajos por convención.
        self.specials = [self.PAD, self.UNK, self.BOS, self.EOS]
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.specials)}
        for tok in sorted(vocab - set(self.specials)):
            self.token_to_id[tok] = len(self.token_to_id)
        self.id_to_token: Dict[int, str] = {i: t for t, i in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        tokens = text.lower().split()
        ids: List[int] = []
        if add_bos:
            ids.append(self.token_to_id[self.BOS])
        for tok in tokens:
            ids.append(self.token_to_id.get(tok, self.token_to_id[self.UNK]))
        if add_eos:
            ids.append(self.token_to_id[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        out: List[str] = []
        for i in ids:
            tok = self.id_to_token.get(i, self.UNK)
            if tok in self.specials:
                continue  # ocultamos tokens de control al "leer"
            out.append(tok)
        return " ".join(out)


# ──────────────────────────────────────────────────────────────────────────────
# 2) Tokenizador real con Hugging Face (subpalabra BPE, usado en GPT-2/Llama)
# ──────────────────────────────────────────────────────────────────────────────

def demo_real_tokenizer() -> Tuple[int, List[str], List[int]]:
    """
    Carga el tokenizer de GPT-2 (no el modelo, solo el vocabulario + reglas BPE)
    y demuestra encode/decode + truncamiento.
    """
    from transformers import AutoTokenizer  # import perezoso

    try:
        tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    except Exception as exc:  # sin red o sin huggingface_hub configurado
        raise RuntimeError(
            "No se pudo descargar el tokenizer 'gpt2'. "
            "Verifica conexión o usa uno local (AutoTokenizer.from_pretrained('./mi_dir'))."
        ) from exc

    text = "Retrieval-Augmented Generation potencia a los LLM con contexto externo."
    encoded = tok(text, add_special_tokens=True)

    input_ids: List[int] = encoded["input_ids"]
    tokens: List[str] = tok.convert_ids_to_tokens(input_ids)

    # El LLM verá SOLO esto:
    return tok.vocab_size, tokens, input_ids


# ──────────────────────────────────────────────────────────────────────────────
# 3) Utilidades didácticas para imprimir la "visión del LLM"
# ──────────────────────────────────────────────────────────────────────────────

def show_llm_view(label: str, tokens: List[str], ids: List[int]) -> None:
    print(f"\n=== {label} ===")
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"IDs     ({len(ids)}): {ids}")
    print(f"Decoded:        {' '.join(tokens).replace('Ġ', '·')}")  # Ġ = espacio en GPT-2


def main() -> None:
    # --- Demo 1: tokenizer toy ---
    corpus = [
        "el gato come pescado",
        "el perro come carne",
        "los llatlm procesan tokens",
    ]
    toy = ToyTokenizer(corpus)

    print("=== Mini tokenizer (vocabulario toy) ===")
    print(f"Tamaño de vocabulario: {toy.vocab_size}")
    print(f"Mapping token -> id (muestra): "
          f"{dict(list(toy.token_to_id.items())[:8])}")

    text = "El gato come atún"
    ids = toy.encode(text)
    print(f"\nTexto original:    {text!r}")
    print(f"Tokens (split):    {text.split()}")
    print(f"IDs que ve el LLM: {ids}")
    print(f"Decodificado:      {toy.decode(ids)!r}")

    # Caso "fuera de vocabulario" -> UNK
    oov_text = "El ornitorrinco come atún"
    print(f"\nTexto con palabra nueva: {oov_text!r}")
    print(f"IDs que ve el LLM: {toy.encode(oov_text)}  (nota el <UNK>)")

    # --- Demo 2: tokenizer real (Hugging Face, GPT-2 BPE) ---
    try:
        vocab_size, tokens, ids = demo_real_tokenizer()
        print(f"\n=== Tokenizer real (gpt2, BPE) ===")
        print(f"Tamaño de vocabulario: {vococab_size:,}")
        show_llm_view("GPT-2 BPE sobre una frase en español", tokens, ids)

        # Truncamiento: los LLM tienen ventana fija (ej. 8k, 32k, 128k tokens)
        long_text = ("Retrieval-Augmented Generation. " * 200).strip()
        enc_trunc = demo_real_tokenizer.__globals__["AutoTokenizer"].from_pretrained(
            "gpt2", use_fast=True
        )(long_text, max_length=20, truncation=True, add_special_tokens=False)
        print(f"\nTexto largo (200 repeticiones) truncado a 20 tokens:")
        print(f"  IDs: {enc_trunc['input_ids']}")
    except Exception as exc:
        print(f"\n[WARN] Demo con HF Transformers omitida: {exc}")


if __name__ == "__main__":
    main()