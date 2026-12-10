"""LLM clients: the OpenAI-compatible server client (llama.cpp / vLLM / Ollama) and the in-process Transformers client.
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Protocol


class LLMClient(Protocol):
    """One method: given the prompt and the answer's JSON schema, return the raw reply text."""
    model: str
    adapter: str
    def complete(self, system: str, user: str, schema: dict) -> str: ...


class OpenAICompatClient:
    """Qwen behind any OpenAI-compatible server: llama.cpp `llama-server`, vLLM or Ollama.

    The server owns the model (loaded once, shared by all callers) and may decode several
    requests at once (llama-server `--parallel N`, vLLM continuous batching), so this client
    takes no lock: concurrent callers really run in parallel on the server.

    Temperature 0, thinking off, reply constrained by the JSON schema (guided decoding).
    One pooled HTTP connection set is reused across requests (thread-safe).
    `base_url` is the OpenAI-style root, e.g. http://127.0.0.1:8080/v1 (llama.cpp default port).
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1",
                 model: str = "qwen2.5-1.5b-instruct-q4_k_m", adapter: str = "none",
                 timeout: float = 120.0, api_key: str = "local", max_tokens: int = 200,
                 max_connections: int = 32) -> None:
        self.base_url, self.model, self.adapter = base_url.rstrip("/"), model, adapter
        self.timeout, self.api_key, self.max_tokens = timeout, api_key, max_tokens
        self.max_connections = max_connections
        self._http = None
        self._http_lock = threading.Lock()
        self._tl = threading.local()                       # per-thread: token usage of the last call

    @property
    def last_usage(self) -> Optional[dict]:
        """Token counts of the most recent call made by the calling thread, if the server reported them."""
        return getattr(self._tl, "usage", None)

    def _client(self):
        if self._http is None:
            import httpx
            with self._http_lock:
                if self._http is None:
                    self._http = httpx.Client(
                        timeout=self.timeout, headers={"Authorization": f"Bearer {self.api_key}"},
                        limits=httpx.Limits(max_connections=self.max_connections,
                                            max_keepalive_connections=self.max_connections))
        return self._http

    def healthy(self) -> bool:
        """True when the server is up and its model is loaded (llama-server and vLLM: /health)."""
        root = self.base_url.removesuffix("/v1")
        try:
            r = self._client().get(f"{root}/health", timeout=5)
            if r.status_code == 404:                       # servers without /health (e.g. Ollama)
                r = self._client().get(f"{self.base_url}/models", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def complete(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "template_answer", "schema": schema,
                                                "strict": True}},
            "chat_template_kwargs": {"enable_thinking": False},   # Qwen3: thinking off
        }
        r = self._client().post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        self._tl.usage = ({"prompt_tokens": usage.get("prompt_tokens"),
                           "completion_tokens": usage.get("completion_tokens")} if usage else None)
        return data["choices"][0]["message"]["content"]


class HFTransformersClient:
    """Qwen instruct model run in-process with Hugging Face Transformers (offline once downloaded).

    - Greedy decoding (temperature 0), thinking off.
    - Guided JSON: lm-format-enforcer masks every token that would break the answer schema,
      so only an allowed template ID can be produced (same guarantee as vLLM guided decoding).
    - GPU when CUDA is available (fp16), otherwise CPU. `load_in_4bit=True` uses bitsandbytes
      (GPU only) so a 7B model fits in 8 GB of VRAM.
    - The model is downloaded to `cache_dir` (or HF_HOME) on first use; set it to a roomy drive.

    Any Qwen instruct checkpoint works, e.g. Qwen/Qwen2.5-1.5B-Instruct (dev) or
    Qwen/Qwen2.5-7B-Instruct (needs ~15 GB disk, ~5 GB VRAM in 4-bit).
    """

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", adapter: str = "none",
                 cache_dir: str | None = None, device: str | None = None,
                 load_in_4bit: bool = False, max_new_tokens: int = 120) -> None:
        self.model, self.adapter = model, adapter
        self.cache_dir, self.load_in_4bit, self.max_new_tokens = cache_dir, load_in_4bit, max_new_tokens
        self._device = device
        self._tok = self._lm = self._enf_data = None
        self._lock = threading.RLock()      # one generation at a time; model is not thread-safe
        self._tl = threading.local()
        self.load_count = 0                 # how many times the weights were loaded (should stay 1)

    @property
    def device(self) -> str:
        return self._device or ("cuda" if _cuda_available() else "cpu")

    @property
    def last_usage(self) -> Optional[dict]:
        return getattr(self._tl, "usage", None)

    @property
    def is_loaded(self) -> bool:
        return self._lm is not None and self._enf_data is not None

    def load(self) -> None:
        """Load weights and build the JSON-enforcer vocabulary once. Idempotent and thread-safe.

        A service calls this at startup so no request ever pays the load time.
        """
        with self._lock:
            if self._lm is None:
                self._load_weights()
                self.load_count += 1
            if self._enf_data is None:
                self._enforcer_data()

    def warmup(self, system: str, user: str, schema: dict) -> float:
        """Run one throw-away generation so the first real request is not slower; returns seconds."""
        import time
        t = time.perf_counter()
        self.complete(system, user, schema)
        return time.perf_counter() - t

    def _load_weights(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw: dict = {"cache_dir": self.cache_dir}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            kw["device_map"] = {"": 0}
        else:
            kw["dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model, cache_dir=self.cache_dir)
        self._lm = AutoModelForCausalLM.from_pretrained(self.model, **kw)
        if not self.load_in_4bit:
            self._lm.to(self.device)
        self._lm.eval()

    def _enforcer_data(self):
        """Tokenizer vocabulary for lm-format-enforcer, built once per client.

        Written against the library's core classes because its transformers integration
        module does not import under transformers 5.
        """
        if self._enf_data is None:
            from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData
            tok = self._tok
            zero = tok.encode("0")[-1]
            special = set(tok.all_special_ids)
            vocab = []
            for i in range(len(tok)):
                if i in special:
                    continue
                after0 = tok.decode([zero, i])[1:]          # keeps a leading space if word-start
                vocab.append((i, after0, len(after0) > len(tok.decode([i]))))
            self._enf_data = TokenEnforcerTokenizerData(
                vocab, lambda ids: tok.decode(ids).rstrip("�"), tok.eos_token_id, False, len(tok))
        return self._enf_data

    def complete(self, system: str, user: str, schema: dict) -> str:
        with self._lock:                # serialise generation; callers queue here
            return self._generate(system, user, schema)

    def _generate(self, system: str, user: str, schema: dict) -> str:
        import torch
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.tokenenforcer import TokenEnforcer
        self.load()                     # no-op once loaded
        prompt = self._tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self._tok(prompt, return_tensors="pt").to(self._lm.device)
        enforcer = TokenEnforcer(self._enforcer_data(), JsonSchemaParser(schema))

        def guide(batch_id, sent):      # allowed next tokens for the schema, given text so far
            return enforcer.get_allowed_tokens(sent.tolist()).allowed_tokens
        with torch.no_grad():
            out = self._lm.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    prefix_allowed_tokens_fn=guide,
                                    pad_token_id=self._tok.eos_token_id)
        n_in = int(inputs["input_ids"].shape[1])
        self._tl.usage = {"prompt_tokens": n_in, "completion_tokens": int(out.shape[1]) - n_in}
        return self._tok.decode(out[0, n_in:], skip_special_tokens=True)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
