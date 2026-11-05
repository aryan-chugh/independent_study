"""Provider-agnostic LLM / MT clients with usage accounting and a disk cache.

Research trials need three things from a model client that production code
usually does not: (1) every call is counted so cost can be compared across
solution paths, (2) identical prompts are cached on disk so re-running a sweep
is free and deterministic, and (3) tests can swap in a scripted fake.

Backends
--------
* ``gemini``   – Google Gemini through ``google-genai`` (``GEMINI_API_KEY``).
* ``openai``   – any OpenAI-compatible ``/chat/completions`` endpoint: Ollama,
                 vLLM, llama.cpp server, OpenRouter, OpenAI (``OPENAI_API_KEY``,
                 ``OPENAI_BASE_URL``). This is the route to small local models
                 such as Qwen2.5-1.5B-Instruct or Llama-3.2-3B.
* ``hf``       – a Hugging Face chat model run in-process with transformers
                 (``hf:Qwen/Qwen2.5-7B-Instruct@4bit``); no server, works on a
                 cluster node with only PyPI/HF access.
* ``sarvam``   – Sarvam ``/translate`` (Mayura) for English→Indic MT
                 (``SARVAM_API_KEY``); exposed as a :class:`Translator`.
* ``scripted`` – deterministic fake for tests and dry runs.

Use :func:`get_llm` / :func:`get_translator` with a spec string such as
``"gemini:gemini-2.5-flash"`` or ``"openai:qwen2.5:1.5b-instruct"``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol


# --------------------------------------------------------------------------- usage


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0

    def snapshot(self) -> "Usage":
        return Usage(self.calls, self.input_tokens, self.output_tokens, self.cache_hits)

    def __sub__(self, other: "Usage") -> "Usage":
        return Usage(
            self.calls - other.calls,
            self.input_tokens - other.input_tokens,
            self.output_tokens - other.output_tokens,
            self.cache_hits - other.cache_hits,
        )


USAGE = Usage()
_lock = threading.Lock()


def _record(inp: int, out: int, cached: bool) -> None:
    with _lock:
        if cached:
            USAGE.cache_hits += 1
        else:
            USAGE.calls += 1
            USAGE.input_tokens += inp
            USAGE.output_tokens += out


def approx_tokens(text: str) -> int:
    """Rough token estimate used when a provider does not report usage.

    Devanagari is tokenised far less efficiently than Latin script by most
    BPE vocabularies, so it is weighted ~3x per character.
    """
    latin = sum(1 for c in text if ord(c) < 0x0900)
    indic = len(text) - latin
    return max(1, round(latin / 4 + indic / 1.3))


_TRANSIENT = ("429", "500", "502", "503", "504", "resource_exhausted", "unavailable", "rate limit", "too many requests",
              "timed out", "timeout", "connection reset", "connection aborted")


def with_retries(fn: Callable[[], Any], attempts: int = 6, base_s: float = 2.0, sleep: Callable[[float], None] = time.sleep):
    """Call ``fn``; on rate-limit / server / network errors wait 2, 4, 8... s (max 60) and try again.

    Anything else (bad key, malformed request) is raised immediately: retrying cannot fix it and would
    only burn quota. A final failure re-raises the last error so the benchmark logs it as a result.
    """
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider SDKs raise many unrelated types
            msg = f"{type(e).__name__} {e}".lower()
            status = getattr(getattr(e, "response", None), "status_code", None)
            transient = (status in (429, 500, 502, 503, 504)) if status is not None else any(t in msg for t in _TRANSIENT)
            if not transient or i == attempts - 1:
                raise
            sleep(min(60.0, base_s * 2**i))


# --------------------------------------------------------------------------- cache


class DiskCache:
    """JSON-file-per-key cache. Safe to share between processes."""

    def __init__(self, root: str | None = None):
        self.root = root or os.environ.get("ISDUB_CACHE", os.path.join(".cache", "llm"))

    def _path(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key + ".json")

    @staticmethod
    def key(*parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        p = self._path(key)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def put(self, key: str, value: Any) -> None:
        p = self._path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, p)


# --------------------------------------------------------------------------- protocols


class LLM(Protocol):
    name: str

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
        n: int = 1,
    ) -> list[str]:
        """Return ``n`` completions for ``prompt``."""
        ...


class Translator(Protocol):
    name: str

    def translate(self, text: str, *, src: str = "en", tgt: str = "hi", mode: str = "code-mixed") -> str: ...


class _CachedLLM:
    """Base class: adds caching and usage accounting around ``_call``."""

    name = "base"

    def __init__(self, model: str, cache: DiskCache | None = None, use_cache: bool = True):
        self.model = model
        self.cache = cache or DiskCache()
        self.use_cache = use_cache

    def _call(self, prompt: str, system: str | None, temperature: float, max_tokens: int,
              json_mode: bool, n: int) -> tuple[list[str], int, int]:
        raise NotImplementedError

    def complete(self, prompt, *, system=None, temperature=0.0, max_tokens=1024, json_mode=False, n=1):
        key = DiskCache.key(self.name, self.model, prompt, system, temperature, max_tokens, json_mode, n)
        # Sampling at temperature > 0 is only cacheable because we key on n as well;
        # a sweep that wants fresh samples should pass use_cache=False.
        if self.use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                _record(0, 0, cached=True)
                return hit
        outs, tin, tout = with_retries(lambda: self._call(prompt, system, temperature, max_tokens, json_mode, n))
        _record(tin, tout, cached=False)
        if self.use_cache:
            self.cache.put(key, outs)
        return outs


class GeminiLLM(_CachedLLM):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.5-flash", **kw):
        super().__init__(model, **kw)
        from google import genai  # lazy: optional dependency

        self._client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    def _call(self, prompt, system, temperature, max_tokens, json_mode, n):
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            candidate_count=n,
            response_mime_type="application/json" if json_mode else None,
        )
        resp = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        outs = [c.content.parts[0].text if c.content and c.content.parts else "" for c in (resp.candidates or [])]
        um = getattr(resp, "usage_metadata", None)
        tin = getattr(um, "prompt_token_count", None) or approx_tokens((system or "") + prompt)
        tout = getattr(um, "candidates_token_count", None) or sum(approx_tokens(o) for o in outs)
        return outs or [""], tin, tout


class OpenAICompatLLM(_CachedLLM):
    """Any ``/v1/chat/completions`` server. Defaults to a local Ollama."""

    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, **kw):
        super().__init__(model, **kw)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")

    def _call(self, prompt, system, temperature, max_tokens, json_mode, n):
        import requests

        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "temperature": temperature,
                                "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        outs: list[str] = []
        tin = tout = 0
        # Many local servers ignore ``n``; issue n requests to be portable.
        for _ in range(n):
            r = requests.post(f"{self.base_url}/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {self.api_key}"}, timeout=300)
            r.raise_for_status()
            data = r.json()
            outs.append(data["choices"][0]["message"]["content"] or "")
            u = data.get("usage") or {}
            tin += u.get("prompt_tokens") or approx_tokens((system or "") + prompt)
            tout += u.get("completion_tokens") or approx_tokens(outs[-1])
        return outs, tin, tout


class HFLocalLLM(_CachedLLM):
    """A Hugging Face chat model run in-process with transformers; no server needed.

    Spec ``hf:<repo>[@4bit|@8bit]``, e.g. ``hf:Qwen/Qwen2.5-7B-Instruct@4bit`` (~5.5 GB
    VRAM via bitsandbytes NF4). Weights are shared by every instance in a process,
    so a translator and a debate persona on the same model load it once.
    """

    name = "hf"
    _loaded: dict[tuple[str, str | None], tuple[Any, Any]] = {}

    def __init__(self, model: str, quant: str | None = None, **kw):
        super().__init__(model + (f"@{quant}" if quant else ""), **kw)
        self.repo, self.quant = model, quant

    def _load(self):
        key = (self.repo, self.quant)
        if key not in HFLocalLLM._loaded:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from .device import default_device

            cuda = default_device() == "cuda"
            kw: dict[str, Any] = {"torch_dtype": torch.float16 if cuda else torch.float32}
            if cuda:
                kw["device_map"] = "auto"
            if self.quant in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig

                kw["quantization_config"] = (
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16)
                    if self.quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            tok = AutoTokenizer.from_pretrained(self.repo)
            model = AutoModelForCausalLM.from_pretrained(self.repo, **kw).eval()
            HFLocalLLM._loaded[key] = (tok, model)
        return HFLocalLLM._loaded[key]

    @classmethod
    def unload_all(cls) -> None:
        """Free GPU memory before another heavy model (TTS, ASR) is loaded."""
        cls._loaded.clear()
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    def _call(self, prompt, system, temperature, max_tokens, json_mode, n):
        import torch

        tok, model = self._load()
        if json_mode:
            prompt += "\n\nRespond with valid JSON only."
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        # Qwen3-style templates think out loud unless told not to; other templates ignore the flag.
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False).to(model.device)
        gen: dict[str, Any] = {"max_new_tokens": max_tokens, "num_return_sequences": n,
                               "pad_token_id": tok.pad_token_id or tok.eos_token_id}
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), **gen)
        new = out[:, ids.shape[1]:]
        texts = [tok.decode(o, skip_special_tokens=True).strip() for o in new]
        tout = int((new != gen["pad_token_id"]).sum())
        return texts, int(ids.shape[1]), tout


class ScriptedLLM:
    """Deterministic fake. ``responder`` maps (prompt, system) -> completion.

    Counts usage like a real backend so cost accounting can be unit-tested.
    """

    name = "scripted"

    def __init__(self, responder: Callable[[str, str | None], str] | list[str]):
        if isinstance(responder, list):
            queue = list(responder)

            def _next(_p, _s):
                return queue.pop(0) if queue else ""

            self._responder = _next
        else:
            self._responder = responder
        self.model = "scripted"
        self.prompts: list[tuple[str, str | None]] = []

    def complete(self, prompt, *, system=None, temperature=0.0, max_tokens=1024, json_mode=False, n=1):
        self.prompts.append((prompt, system))
        outs = [self._responder(prompt, system) for _ in range(n)]
        _record(approx_tokens((system or "") + prompt), sum(approx_tokens(o) for o in outs), cached=False)
        return outs


# --------------------------------------------------------------------------- translators


class LLMTranslator:
    """Translation through a chat LLM, with optional do-not-translate terms."""

    def __init__(self, llm: LLM, style_note: str | None = None):
        self.llm = llm
        self.name = f"llm[{llm.name}]"
        self.style_note = style_note

    def translate(self, text, *, src="en", tgt="hi", mode="code-mixed", keep_terms: list[str] | None = None,
                  extra: str | None = None) -> str:
        lang = LANG_NAMES.get(tgt, tgt)
        style = {
            "code-mixed": f"natural spoken code-mixed {lang} as an Indian professor would say it in class, "
                          "keeping widely used English technical terms in Latin script",
            "formal": f"formal, fully translated {lang}",
            "colloquial": f"colloquial spoken {lang}",
        }.get(mode, mode)
        parts = [f"Translate the following {LANG_NAMES.get(src, src)} lecture text into {style}."]
        if keep_terms:
            parts.append("Keep these terms exactly as written, in English/Latin script: "
                         + ", ".join(sorted(set(keep_terms))) + ".")
        if self.style_note:
            parts.append(self.style_note)
        if extra:
            parts.append(extra)
        parts.append("Return only the translation, no notes.\n\nText:\n" + text)
        return self.llm.complete("\n".join(parts), temperature=0.0)[0].strip()


class SarvamTranslator:
    """Sarvam Mayura ``/translate`` endpoint (supports ``code-mixed`` mode natively)."""

    name = "sarvam"
    URL = "https://api.sarvam.ai/translate"

    def __init__(self, model: str = "mayura:v1", api_key: str | None = None, cache: DiskCache | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY", "")
        self.cache = cache or DiskCache()

    def translate(self, text, *, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None) -> str:
        import requests

        key = DiskCache.key(self.name, self.model, text, src, tgt, mode)
        hit = self.cache.get(key)
        if hit is not None:
            _record(0, 0, cached=True)
            return hit
        body = {
            "input": text,
            "source_language_code": SARVAM_CODES.get(src, src),
            "target_language_code": SARVAM_CODES.get(tgt, tgt),
            "model": self.model,
            "mode": mode,
        }
        def call():
            r = requests.post(self.URL, json=body, headers={"api-subscription-key": self.api_key}, timeout=120)
            r.raise_for_status()
            return r.json()["translated_text"]

        out = with_retries(call)
        _record(approx_tokens(text), approx_tokens(out), cached=False)
        self.cache.put(key, out)
        return out


LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu", "od": "Odia", "or": "Odia", "ta": "Tamil",
              "bn": "Bengali", "mr": "Marathi", "kn": "Kannada", "ml": "Malayalam", "gu": "Gujarati"}
SARVAM_CODES = {"en": "en-IN", "hi": "hi-IN", "te": "te-IN", "od": "od-IN", "or": "od-IN", "ta": "ta-IN",
                "bn": "bn-IN", "mr": "mr-IN", "kn": "kn-IN", "ml": "ml-IN", "gu": "gu-IN"}


# --------------------------------------------------------------------------- factories


def get_llm(spec: str, **kw) -> LLM:
    """``"gemini:gemini-2.5-flash"``, ``"openai:qwen2.5:1.5b-instruct"``, ``"scripted"``."""
    backend, _, model = spec.partition(":")
    if backend == "gemini":
        return GeminiLLM(model or "gemini-2.5-flash", **kw)
    if backend == "openai":
        if not model:
            raise ValueError("openai backend needs a model, e.g. openai:qwen2.5:1.5b-instruct")
        return OpenAICompatLLM(model, **kw)
    if backend == "hf":
        repo, _, quant = model.partition("@")
        if not repo:
            raise ValueError("hf backend needs a model, e.g. hf:Qwen/Qwen2.5-7B-Instruct@4bit")
        return HFLocalLLM(repo, quant or None, **kw)
    if backend == "scripted":
        return ScriptedLLM(lambda p, s: "")
    raise ValueError(f"unknown LLM backend {backend!r}")


def get_translator(spec: str, **kw) -> Translator:
    """``"sarvam"`` or any :func:`get_llm` spec (wrapped as :class:`LLMTranslator`)."""
    if spec.split(":")[0] == "sarvam":
        model = spec.partition(":")[2] or "mayura:v1"
        return SarvamTranslator(model, **kw)
    return LLMTranslator(get_llm(spec, **kw))


# --------------------------------------------------------------------------- helpers

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str, default: Any = None) -> Any:
    """Parse JSON from an LLM reply, tolerating code fences and leading prose."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = t.find(open_c), t.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                continue
    return default
