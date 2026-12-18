
"""LLM-based matcher: prompt building, API call, answer parsing and caching.
 
Backends
--------
* ``openai``  - any OpenAI-compatible chat-completions endpoint (OpenAI, OpenRouter,
                Groq, a local Ollama server at http://localhost:11434/v1, ...).
                Configured via LLM_BASE_URL, LLM_API_KEY, LLM_MODEL in ``.env``.
* ``mock``    - a deterministic string-similarity heuristic. NOT an LLM. Only for
                testing the pipeline offline; never report its numbers as results.
 
Every request/answer is cached in a JSONL file keyed by (model, prompt, records),
so re-running an experiment costs nothing and is exactly reproducible.
"""
from __future__ import annotations
 
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
 
import requests
 
from .load_data import Pair, Record
 
# ---------------------------------------------------------------------------
# Prompts. Written for this project; the rule-guided prompt follows the identity
# definition of the Billiger.de benchmark (variants are different products).
# For exact comparability with the paper, paste its prompt text here instead and
# note that in your report.
# ---------------------------------------------------------------------------
PRODUCT_PROMPTS = {
    "simple": (
        "Do the following two product offers refer to the same real-world product? "
        "Reply with exactly one word: YES or NO."
    ),
    "rule_guided": (
        "You are an expert in product matching. Decide whether the two offers below "
        "describe exactly the same product, meaning they would carry the same GTIN/barcode.\n"
        "Rules:\n"
        "- Variants of a product line are DIFFERENT products: any difference in size, colour, "
        "capacity, dimensions, configuration, model number or pack quantity means NO.\n"
        "- If identifying attributes conflict, answer NO.\n"
        "- Missing information in one offer is not by itself a conflict.\n"
        "- Answer YES only if there is positive evidence that both offers are the same product.\n"
        "Reply with exactly one word: YES or NO."
    ),
    "typo_tolerant": (
        "You are an expert in product matching on messy real-world e-commerce listings. "
        "Decide whether the two offers below refer to the same real-world product.\n"
        "Rules:\n"
        "- Real listings often contain human typos, 1-character keyboard/OCR mistakes (even inside "
        "titles or model codes), shuffled word order, abbreviations, casing differences, extra "
        "marketing words, or missing descriptions/brands. Do NOT reject a match solely because of "
        "minor surface noise or a likely 1-character typo.\n"
        "- Answer NO only when there is clear evidence of a genuinely different product or variant "
        "(e.g. clearly different size, colour, capacity, pack quantity, or a different product generation/model).\n"
        "Reply with exactly one word: YES or NO."
    ),
    "few_shot": (
        "Decide whether two product offers refer to the same real-world product. "
        "Real listings may contain typos, missing details, or reordered words, whereas genuine "
        "variant differences (size, colour, generation, capacity) mean NO.\n\n"
        "Example 1:\n"
        "Offer 1:\nBrand: Sony\nName: Sony WH-1000XM4 Wireless Headphones Black\n\n"
        "Offer 2:\nBrand: Sony\nName: Sony WH-1000XN4 Wireless Headphnoes black\n\n"
        "Answer: YES\n\n"
        "Example 2:\n"
        "Offer 1:\nBrand: Sony\nName: Sony WH-1000XM4 Wireless Headphones Black\n\n"
        "Offer 2:\nBrand: Sony\nName: Sony WH-1000XM5 Wireless Headphones Black\n\n"
        "Answer: NO\n\n"
        "Example 3:\n"
        "Offer 1:\nBrand: Velto\nName: Velto Trailrunner 2 Running Shoe Grey 43\n\n"
        "Offer 2:\nBrand: Velto\nName: Velto Trailrunner 2 Running Shoe Grey 44\n\n"
        "Answer: NO\n\n"
        "Now judge the following pair. Reply with exactly one word: YES or NO."
    ),
    "cot": (
        "You are an expert in product matching. Decide whether the two offers below refer to the "
        "same real-world product.\n"
        "In 1-2 short sentences, compare the brand, model/title, and key attributes, explicitly "
        "noting whether any difference looks like a minor typo/formatting difference or a genuinely "
        "different product/variant. Then end with 'Answer: YES' or 'Answer: NO'."
    ),
}
 
CD_PROMPTS = {
    "simple": (
        "Do the following two records describe the same music CD? "
        "Reply with exactly one word: YES or NO."
    ),
    "rule_guided": (
        "You are an expert in music metadata. Decide whether the two records below describe "
        "the same CD release (same artist, same album, same disc).\n"
        "Rules:\n"
        "- Different discs of a set (e.g. cd1 vs cd2), different volumes of a series, or clearly "
        "different track lists are DIFFERENT CDs: answer NO.\n"
        "- Spelling variations, typos, abbreviations, different capitalisation, missing values "
        "and different genre/category labels are not by themselves a conflict.\n"
        "- Answer YES only if there is positive evidence that both records are the same CD.\n"
        "Reply with exactly one word: YES or NO."
    ),
    "typo_tolerant": (
        "You are an expert in music metadata on messy user-submitted CD databases (like freeDB). "
        "Decide whether the two records below describe the same music CD release.\n"
        "Rules:\n"
        "- User submissions frequently contain 1-character typos, misspelled titles/artists, "
        "reordered words, abbreviations, casing changes, or missing tracklists/years/genres. "
        "Do NOT reject a match solely because of minor spelling typos, word order, or missing details.\n"
        "- Answer NO only when there is clear conflict indicating a different release (different artist, "
        "different album, different disc number like cd1 vs cd2, or incompatible track lists).\n"
        "Reply with exactly one word: YES or NO."
    ),
    "few_shot": (
        "Decide whether two records describe the same music CD release. "
        "Tolerate minor typos, shuffled words, casing, and missing metadata, but reject different "
        "discs/volumes or different albums.\n\n"
        "Example 1:\n"
        "Record 1:\nArtist: Coldplay\nTitle: Parachutes\nDetails: Genre: Rock; Year: 2000\n\n"
        "Record 2:\nArtist: Coldplay\nTitle: Parachutse\n\n"
        "Answer: YES\n\n"
        "Example 2:\n"
        "Record 1:\nArtist: Various\nTitle: Bravo Hits Vol. 30 CD1\n\n"
        "Record 2:\nArtist: Various\nTitle: Bravo Hits Vol. 30 CD2\n\n"
        "Answer: NO\n\n"
        "Example 3:\n"
        "Record 1:\nArtist: Backstreet Boys\nTitle: Millennium\nDetails: Year: 1999\n\n"
        "Record 2:\nArtist: Backstreet Boys\nTitle: Millenium\nDetails: Year: 1999\n\n"
        "Answer: YES\n\n"
        "Now judge the following pair. Reply with exactly one word: YES or NO."
    ),
    "cot": (
        "You are an expert in music metadata. Decide whether the two records below describe "
        "the same CD release.\n"
        "In 1-2 short sentences, compare the artist, album title, and details/tracks, explicitly "
        "noting whether any difference looks like a minor typo/missing metadata or a different CD "
        "(e.g., different album or cd1 vs cd2). Then end with 'Answer: YES' or 'Answer: NO'."
    ),
}
 
DOMAINS = {
    "product": {"prompts": PRODUCT_PROMPTS, "item": "Offer", "price_unit": " EUR",
                "labels": {"brand": "Brand", "name": "Name", "description": "Description", "price": "Price"}},
    "cd": {"prompts": CD_PROMPTS, "item": "Record", "price_unit": "",
           "labels": {"brand": "Artist", "name": "Title", "description": "Details", "price": "Price"}},
}
PROMPTS = PRODUCT_PROMPTS  # backwards compatibility
 
SYSTEM_MESSAGE = (
    "You are a binary classifier for record matching. You have no tools and must not "
    "call functions or write code. Respond with exactly one word: YES or NO."
)
COT_SYSTEM_MESSAGE = (
    "You are a binary classifier for record matching. You have no tools and must not "
    "call functions or write code. Give a brief 1-2 sentence comparison, then end with "
    "'Answer: YES' or 'Answer: NO'."
)
PROMPT_NAMES = ["simple", "rule_guided", "typo_tolerant", "few_shot", "cot"]


def system_message(prompt_name: str) -> str:
    return COT_SYSTEM_MESSAGE if prompt_name == "cot" else SYSTEM_MESSAGE
 
 
def prompt_text(prompt_name: str, domain: str = "product") -> str:
    return DOMAINS[domain]["prompts"][prompt_name]
 
 
def serialize(rec: Record, domain: str = "product") -> str:
    d = DOMAINS[domain]
    lab = d["labels"]
    parts = []
    if rec.brand:
        parts.append(f"{lab['brand']}: {rec.brand}")
    parts.append(f"{lab['name']}: {rec.name}")
    if rec.description:
        parts.append(f"{lab['description']}: {rec.description}")
    if rec.price:
        parts.append(f"{lab['price']}: {rec.price}{d['price_unit']}")
    return "\n".join(parts)
 
 
def build_prompt(prompt_name: str, left: Record, right: Record, domain: str = "product") -> str:
    item = DOMAINS[domain]["item"]
    return (
        f"{prompt_text(prompt_name, domain)}\n\n"
        f"{item} 1:\n{serialize(left, domain)}\n\n"
        f"{item} 2:\n{serialize(right, domain)}\n\n"
        "Answer:"
    )
 
 
_YES = {"YES", "JA", "MATCH", "TRUE", "1", "Y"}
_NO = {"NO", "NEIN", "NON_MATCH", "NONMATCH", "FALSE", "0", "N"}
 
 
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
 
 
def parse_answer(text: str | None) -> int | None:
    """Map a model answer to 1 / 0, or None if it cannot be parsed.
 
    1. If the answer starts with YES/NO (or JA/NEIN), use that.
    2. Otherwise use the LAST standalone YES or NO in the text (models that explain
       first usually end with "Therefore, the answer is: NO").
    Reasoning blocks (<think>...</think>) are ignored.
    """
    if not text:
        return None
    text = _THINK_RE.sub(" ", text).strip().upper()
    toks = re.findall(r"[A-Z_0-9]+", text)
    if not toks:
        return None
    if toks[0] in _YES:
        return 1
    if toks[0] in _NO:
        return 0
    last = None
    for t in toks:
        if t in ("YES", "JA"):
            last = 1
        elif t in ("NO", "NEIN"):
            last = 0
    return last
 
 
class ResponseCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        entry = json.loads(line)
                        self._data[entry["key"]] = entry
 
    @staticmethod
    def make_key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\x00{prompt}".encode()).hexdigest()
 
    def get(self, key: str) -> dict | None:
        return self._data.get(key)
 
    def put(self, key: str, entry: dict) -> None:
        entry = {"key": key, **entry}
        with self._lock:
            self._data[key] = entry
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
 
 
class BaseMatcher:
    model = "base"
 
    def __init__(self, prompt_name: str = "rule_guided", cache: ResponseCache | None = None,
                 domain: str = "product"):
        if domain not in DOMAINS:
            raise ValueError(f"unknown domain {domain}; choose from {list(DOMAINS)}")
        if prompt_name not in DOMAINS[domain]["prompts"]:
            raise ValueError(f"unknown prompt {prompt_name}; choose from {PROMPT_NAMES}")
        self.prompt_name = prompt_name
        self.domain = domain
        self.cache = cache
        self.min_interval = 0.0  # seconds between API requests (rate limits); set by make_matcher
        self._rate_lock = threading.Lock()
        self._last_call = 0.0
 
    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        with self._rate_lock:
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
 
    def _complete(self, prompt: str) -> str:
        raise NotImplementedError
 
    def predict_records(self, left: Record, right: Record) -> dict:
        prompt = build_prompt(self.prompt_name, left, right, self.domain)
        sys_msg = system_message(self.prompt_name)
        key = ResponseCache.make_key(self.model, sys_msg + "\x00" + prompt)
        if self.cache and (hit := self.cache.get(key)):
            return {"pred": parse_answer(hit["raw"]), "raw": hit["raw"], "cached": True}
        self._throttle()
        raw = self._complete(prompt)
        pred = parse_answer(raw)
        if self.cache:
            self.cache.put(key, {"model": self.model, "prompt_name": self.prompt_name,
                                 "raw": raw, "pred": pred})
        return {"pred": pred, "raw": raw, "cached": False}
 
    def predict(self, pair: Pair) -> dict:
        return self.predict_records(pair.left, pair.right)
 
 
class OpenAICompatibleMatcher(BaseMatcher):
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float | None = None,
                 reasoning_effort: str | None = None,
                 max_retries: int = 5, timeout: int = 120, **kwargs):
        super().__init__(**kwargs)
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.model:
            raise ValueError("No model set. Use --model or LLM_MODEL in .env")
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort or os.environ.get("LLM_REASONING_EFFORT") or None
        self.max_retries = max_retries
        self.timeout = timeout
 
    def _complete(self, prompt: str) -> str:
        body = {"model": self.model, "messages": [{"role": "system", "content": system_message(self.prompt_name)},
                                                  {"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=body,
                                     headers=headers, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"retryable {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"] or ""
            except (requests.RequestException, KeyError) as exc:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"LLM request failed after {self.max_retries} tries: {exc}") from exc
                time.sleep(delay)
                delay *= 2
        return ""
 
 
class AnthropicMatcher(BaseMatcher):
    """Claude via the native Anthropic Messages API (https://api.anthropic.com/v1/messages).
 
    Configure ANTHROPIC_API_KEY and LLM_MODEL (e.g. claude-haiku-5-5, claude-sonnet-5-5) in .env.
    """
 
    API_URL = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"
 
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 temperature: float | None = None, max_tokens: int = 16,
                 max_retries: int = 5, timeout: int = 120, **kwargs):
        super().__init__(**kwargs)
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.model:
            raise ValueError("No model set. Use --model or LLM_MODEL in .env (e.g. claude-haiku-5-5)")
        if not self.api_key:
            raise ValueError("No ANTHROPIC_API_KEY in .env")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.timeout = timeout
 
    def _complete(self, prompt: str) -> str:
        max_toks = max(self.max_tokens, 128) if self.prompt_name == "cot" else self.max_tokens
        body = {"model": self.model, "max_tokens": max_toks, "system": system_message(self.prompt_name),
                "messages": [{"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"x-api-key": self.api_key, "anthropic-version": self.API_VERSION,
                   "content-type": "application/json"}
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(self.API_URL, json=body, headers=headers, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504, 529):
                    raise requests.HTTPError(f"retryable {resp.status_code}: {resp.text[:200]}")
                if resp.status_code >= 400:
                    # not retryable (bad key, unknown model, ...): fail fast with the API message
                    raise RuntimeError(f"Anthropic API error {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"Claude request failed after {self.max_retries} tries: {exc}") from exc
                time.sleep(delay)
                delay *= 2
        return ""
 
 
class MockMatcher(BaseMatcher):
    """Offline stand-in for an LLM (token overlap + number-conflict heuristic)."""
 
    model = "mock-heuristic"
 
    def _complete(self, prompt: str) -> str:
        body = re.split(r"(?:Offer|Record) 1:\n", prompt)[-1]
        o1, o2 = re.split(r"\n\n(?:Offer|Record) 2:\n", body, maxsplit=1)
        o2 = o2.rsplit("\n\nAnswer:", 1)[0]
 
        def name_of(block: str) -> str:
            m = re.search(r"^(?:Name|Title): (.*)$", block, re.M)
            return m.group(1) if m else block
 
        t1 = set(re.findall(r"\w+", name_of(o1).lower()))
        t2 = set(re.findall(r"\w+", name_of(o2).lower()))
        jacc = len(t1 & t2) / max(1, len(t1 | t2))
        n1 = {t for t in t1 if any(ch.isdigit() for ch in t)}
        n2 = {t for t in t2 if any(ch.isdigit() for ch in t)}
        conflict = bool(n1 and n2 and n1 != n2)
        return "YES" if jacc >= 0.5 and not conflict else "NO"
 
 
def make_matcher(backend: str, prompt_name: str, cache_path: str | Path | None,
                 model: str | None = None, temperature: float | None = None,
                 domain: str = "product", min_interval: float = 0.0,
                 reasoning_effort: str | None = None,
                 edit_threshold: float = 0.72) -> BaseMatcher:
    cache = ResponseCache(cache_path) if cache_path else None
    if backend == "mock":
        m = MockMatcher(prompt_name=prompt_name, cache=cache, domain=domain)
    elif backend == "edit_distance":
        from .edit_distance_matcher import EditDistanceMatcher
        m = EditDistanceMatcher(threshold=edit_threshold, prompt_name=prompt_name,
                                cache=None, domain=domain)
    elif backend == "hybrid":
        from .hybrid_matcher import make_hybrid_matcher
        m = make_hybrid_matcher(
            "openai", prompt_name=prompt_name, cache_path=cache_path,
            model=model, temperature=temperature, domain=domain,
            min_interval=min_interval, reasoning_effort=reasoning_effort,
        )
        return m
    elif backend == "anthropic":
        m = AnthropicMatcher(model=model, temperature=temperature,
                             prompt_name=prompt_name, cache=cache, domain=domain)
    elif backend == "openai":
        m = OpenAICompatibleMatcher(model=model, temperature=temperature,
                                    reasoning_effort=reasoning_effort,
                                    prompt_name=prompt_name, cache=cache, domain=domain)
    else:
        raise ValueError(f"unknown backend {backend}")
    m.min_interval = min_interval
    return m


