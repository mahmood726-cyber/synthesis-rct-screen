"""L3: independent local-LLM eligibility assessment, for HARD CASES ONLY.

The model (Qwen3 via Ollama) gives a structured, per-criterion judgement with a
quote from the record and a quote of the verbatim exclusion rule as evidence.
The layer can only ever *exclude* a record, and only when all of these hold:

  * the abstract is present;
  * the reply parses as the L3 JSON shape (its own parser, nothing shared);
  * the overall verdict is "exclude";
  * at least one criterion is "violates";
  * verbatim criteria exist for the review;
  * EVERY "violates" criterion carries both an abstract/title quote and a rule
    quote found in their respective texts sent to the model, normalised ONLY
    for whitespace and Unicode NFC;
  * a "violates" is never against a criterion the review left unspecified;
  * the prompt was not truncated by the model's context window.

Everything else (unclear, no violation, parse failure, missing / short /
hallucinated quote, timeout, model down, missing abstract, any exception) routes
HUMAN with a specific flag, and failures carry the (truncated) raw model output
in the reason so they can be diagnosed.

Deployment (measured 2026-12-01): Ollama 0.40.19 on a local GPU-less machine, bound to
127.0.0.1:11434 (OLLAMA_NO_CLOUD=1); the CPU workstation reaches it through an SSH tunnel
(`ssh -N -L 127.0.0.1:11435:127.0.0.1:11434 <ollama-host>`, OLLAMA_HOST=http://127.0.0.1:11435).
qwen3:4b on a 4-core i7-8665U CPU: ~4.3 tok/s generation, ~40 s per abstract warm,
~3.1 GB resident. Budget L3 at roughly 80-90 hard cases per hour.

Cloud models are out of scope.
TODO(cloud): a cloud client (e.g. Gemini via agy) may only ever be used for
records from PUBLIC, licensed datasets; add a per-record licence gate here
before any such client is allowed. Nothing else is implemented for it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping, Optional, Protocol

from srs.layers.base import make
from srs.records import Criteria, Decision, Record

LAYER = "L3_llm"
CRITERIA_KEYS = ("population", "intervention", "comparator", "outcomes", "design")
ASSESSMENTS = ("meets", "unclear", "violates")
VERDICTS = ("include", "exclude", "unclear")
PROMPT_VERSION = "l3-prompt-v2"
MIN_QUOTE_CHARS = 12          # a quote shorter than this proves nothing
RAW_IN_REASON = 400           # chars of raw model output kept in a failure reason

DESIGN_TEXT = {
    "RCT": "randomised controlled trial (random allocation of participants to arms)",
    "RCT+quasi": "randomised or quasi-randomised controlled trial",
    "any": "any primary study design",
}

# JSON schema handed to Ollama's `format` (structured outputs). The same shape is
# re-validated locally in parse_reply(); the server-side constraint is a help,
# never trusted on its own.
_CRIT_SCHEMA = {
    "type": "object",
    "properties": {
        "assessment": {"type": "string", "enum": list(ASSESSMENTS)},
        "abstract_quote": {"type": "string"},
        "rule_quote": {"type": "string"},
    },
    "required": ["assessment", "abstract_quote", "rule_quote"],
}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "object",
            "properties": {k: _CRIT_SCHEMA for k in CRITERIA_KEYS},
            "required": list(CRITERIA_KEYS),
        },
        "verdict": {"type": "string", "enum": list(VERDICTS)},
    },
    "required": ["criteria", "verdict"],
}

SYSTEM_PROMPT = """You screen bibliographic records for a systematic review.
Judge ONE record against the review's eligibility criteria using ONLY the record's title and abstract.

For each criterion (population, intervention, comparator, outcomes, design) answer:
- "meets": the record clearly satisfies it, or the review leaves the criterion unspecified;
- "violates": the record CLEARLY and EXPLICITLY fails it;
- "unclear": anything else, including when the abstract does not say.

Default stance: KEEP. For every criterion give "abstract_quote" and "rule_quote".
For "violates", BOTH quotes are required:
- "abstract_quote": a contiguous VERBATIM quote from the title or abstract showing the violation;
- "rule_quote": a contiguous VERBATIM quote of the exclusion rule from VERBATIM REVIEW CRITERIA.
Both quotes must be at least 12 characters. Copy exactly, preserving case and punctuation.
Do not paraphrase, add quotation marks, elide text, or combine separate passages.
Structured eligibility criteria are context only: they are not a source for rule_quote.
For other assessments, use "" for any quote that is unavailable.

"verdict": "exclude" only if at least one criterion is "violates" and EVERY violation has BOTH quotes; "include" if all criteria are "meets"; otherwise "unclear".
When in doubt, keep the record with "unclear" for human review: wrongly excluding a relevant study is far worse than an unnecessary human check.
Reply with JSON only."""


# ---------------------------------------------------------------- client layer

class LLMError(Exception):
    flag = "llm_error"


class LLMUnavailable(LLMError):
    flag = "llm_unavailable"


class LLMTimeout(LLMError):
    flag = "llm_timeout"


class ChatClient(Protocol):
    def model_id(self, model: str) -> str:
        """'<model>@<digest>' for logging; raise LLMUnavailable if unknown."""
        ...

    def chat(self, request: dict) -> dict:
        """POST an Ollama /api/chat body (stream=False); return the response JSON."""
        ...


class OllamaClient:
    """Plain-HTTP Ollama client (urllib, no extra dependency)."""

    def __init__(self, host: Optional[str] = None, timeout: float = 600.0, retries: int = 2,
                 backoff: float = 2.0):
        host = host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        if not host.startswith(("http://", "https://")):
            host = "http://" + host            # Ollama's own OLLAMA_HOST may omit the scheme
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    def _call(self, method: str, path: str, body: Optional[dict], timeout: float) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        last: Exception = LLMUnavailable("no attempt made")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.host + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as e:   # an HTML error page is not data
                    raise LLMError(f"non-JSON HTTP body from {path}: {raw[:200]!r}") from e
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:200]
                if e.code < 500:                   # 4xx will not get better on retry
                    raise LLMError(f"HTTP {e.code} {path}: {detail}") from e
                last = LLMUnavailable(f"HTTP {e.code} {path}: {detail}")
            except TimeoutError as e:
                last = LLMTimeout(f"timeout after {timeout}s on {path}")
            except urllib.error.URLError as e:
                if isinstance(e.reason, TimeoutError) or "timed out" in str(e.reason):
                    last = LLMTimeout(f"timeout after {timeout}s on {path}")
                else:
                    last = LLMUnavailable(f"{self.host} unreachable: {e.reason}")
            except (ConnectionError, OSError) as e:
                last = LLMUnavailable(f"{self.host} connection error: {e}")
            if isinstance(last, LLMTimeout):
                raise last                         # on CPU a timeout retry costs minutes
            if attempt < self.retries:
                time.sleep(self.backoff * (2 ** attempt))
        raise last

    def model_id(self, model: str) -> str:
        tags = self._call("GET", "/api/tags", None, timeout=30)
        for m in tags.get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return f"{model}@{m.get('digest', 'nodigest')[:12]}"
        raise LLMUnavailable(f"model {model!r} not present on {self.host}")

    def version(self) -> str:
        return self._call("GET", "/api/version", None, timeout=30).get("version", "?")

    def chat(self, request: dict) -> dict:
        return self._call("POST", "/api/chat", request, timeout=self.timeout)


# ---------------------------------------------------------------- text helpers

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def normalise(s: str) -> str:
    """Only canonical Unicode equivalence and whitespace may change."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip()


def record_text(rec: Record) -> str:
    """The exact title and abstract sent to the model, with field labels."""
    return f"TITLE: {rec.title or ''}\nABSTRACT: {rec.abstract or ''}"


def quote_check(quote: str, source: str) -> Optional[str]:
    """None if the quote is verifiably in `source`, else the failing reason (a flag)."""
    q = normalise(quote)
    if not q:
        return "llm_missing_quote"
    if len(q) < MIN_QUOTE_CHARS:
        return "llm_quote_too_short"
    if q not in normalise(source):
        return "llm_quote_not_found"
    return None


def load_verbatim_criteria(path: Path | str) -> dict[str, str]:
    """Load local-only criteria_verbatim.jsonl (docs/DATA_P70.md).

    Preserve section text verbatim, joining sections of a review with a newline.
    Neither section labels nor source URLs are quote evidence.
    """
    sections: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            review_id, text = row["review_id"], row["text"]
            if not isinstance(review_id, str) or not review_id.strip():
                raise ValueError("verbatim criteria require a nonempty review_id")
            if not isinstance(text, str):
                raise ValueError("verbatim criteria text must be a string")
            sections.setdefault(review_id, []).append(text)
    return {review_id: "\n".join(texts) for review_id, texts in sections.items()}


def strip_thinking(content: str) -> str:
    content = _THINK.sub("", content or "")
    if "</think>" in content.lower():          # unterminated/opening-less block
        content = content[content.lower().rfind("</think>") + len("</think>"):]
    content = content.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.S)
    return fence.group(1) if fence else content


def parse_reply(content: str) -> dict:
    """Parse and validate the L3 reply shape. Raises ValueError with a reason."""
    obj = json.loads(strip_thinking(content))
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    crit = obj.get("criteria")
    if not isinstance(crit, dict):
        raise ValueError("missing 'criteria' object")
    out = {}
    for k in CRITERIA_KEYS:
        c = crit.get(k)
        if not isinstance(c, dict):
            raise ValueError(f"criterion {k!r} missing")
        a = c.get("assessment")
        if a not in ASSESSMENTS:
            raise ValueError(f"criterion {k!r} has assessment {a!r}")
        out[k] = {"assessment": a}
        for field in ("abstract_quote", "rule_quote"):
            q = c.get(field, "")
            if not isinstance(q, str):
                raise ValueError(f"criterion {k!r} {field} is not a string")
            out[k][field] = q
    v = obj.get("verdict")
    if v not in VERDICTS:
        raise ValueError(f"verdict {v!r}")
    return {"criteria": out, "verdict": v}


def criteria_block(c: Criteria) -> str:
    def show(x):
        return x.strip() if x and x.strip() else "(not specified by the review)"
    lines = [
        f"Review question: {show(c.question)}",
        f"population: {show(c.population)}",
        f"intervention: {show(c.intervention)}",
        f"comparator: {show(c.comparator)}",
        f"outcomes: {show(c.outcomes)}",
        f"design: {DESIGN_TEXT.get(c.design, c.design)}",
    ]
    if c.other and c.other.strip():
        lines.append(f"other: {c.other.strip()}")
    return "\n".join(lines)


def unspecified(c: Criteria) -> set:
    return {k for k in ("population", "intervention", "comparator", "outcomes")
            if not (getattr(c, k) or "").strip()}


# ---------------------------------------------------------------- the layer

class L3LLM:
    """Local quote checker; pass load_verbatim_criteria(path) as verbatim_criteria.

    Without a review's verbatim text, that review always routes HUMAN.
    """

    name = LAYER

    def __init__(self, client: Optional[ChatClient] = None, model_name: str = "qwen3:4b",
                 cache_dir: Optional[Path] = None, use_cache: bool = True, seed: int = 20261201,
                 num_ctx: int = 4096, num_predict: int = 700, protocol_sha: str = "",
                 verbatim_criteria: Optional[Mapping[str, str]] = None):
        self.client = client if client is not None else OllamaClient()
        self.model_name = model_name
        self.seed = seed
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.protocol_sha = protocol_sha
        self.verbatim_criteria = dict(verbatim_criteria or {})
        self.use_cache = use_cache
        self._cache_dir = cache_dir
        self._model_id: Optional[str] = None

    # model id is resolved lazily so that a down server becomes per-record HUMAN, not a crash
    @property
    def model(self) -> str:
        return self._model_id or f"ollama:{self.model_name}@unresolved"

    def cache_dir(self) -> Path:
        if self._cache_dir is None:
            from srs.config import sub
            self._cache_dir = sub("cache/l3")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        return self._cache_dir

    def build_request(self, rec: Record, criteria: Criteria) -> dict:
        verbatim = self.verbatim_criteria.get(rec.review_id, "")
        user = (f"ELIGIBILITY CRITERIA (structured context)\n{criteria_block(criteria)}\n\n"
                f"VERBATIM REVIEW CRITERIA\n{verbatim}\n\n"
                f"RECORD\n{record_text(rec)}\n\nReturn the JSON judgement.")
        return {
            "model": self.model_name,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user}],
            "format": RESPONSE_SCHEMA,
            "think": False,                    # Qwen3: disable thinking; also stripped if present
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "seed": self.seed, "top_k": 1,
                        "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }

    def _cache_key(self, model_id: str, request: dict) -> str:
        prompt = json.dumps({k: v for k, v in request.items() if k != "keep_alive"},
                            sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(f"{PROMPT_VERSION}\n{model_id}\n{prompt}".encode("utf-8")).hexdigest()

    def _ask(self, request: dict) -> tuple[dict, bool]:
        if self._model_id is None:
            self._model_id = "ollama:" + self.client.model_id(self.model_name)
        path = None
        if self.use_cache:
            path = self.cache_dir() / f"{self._cache_key(self._model_id, request)}.json"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8")), True
        resp = self.client.chat(request)
        if not isinstance(resp, dict):
            raise LLMError(f"client returned {type(resp).__name__}, not a dict")
        if path is not None and resp.get("done", True) and resp.get("message"):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(resp, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        return resp, False

    def _human(self, rec, flags, reason, raw: Optional[str] = None) -> Decision:
        if raw is not None:                       # empty output is still evidence: record it
            reason = f"{reason} | raw={raw[:RAW_IN_REASON]!r}"
        return make(rec, LAYER, "HUMAN", reason=reason, flags=flags, model=self.model,
                    protocol_sha=self.protocol_sha)

    def decide_one(self, rec: Record, criteria: Criteria) -> Decision:
        if rec.abstract is None or not rec.abstract.strip():
            return self._human(rec, ["missing_abstract"], "no abstract: L3 never excludes")
        verbatim = self.verbatim_criteria.get(rec.review_id, "")
        if not normalise(verbatim):
            return self._human(rec, ["llm_no_verbatim_criteria"],
                               "no verbatim review criteria: L3 never excludes")
        # Snapshot the exact evidence texts used to build this request.
        sources = (rec.title or "", rec.abstract)
        request = self.build_request(rec, criteria)
        try:
            resp, _cached = self._ask(request)
        except LLMError as e:
            return self._human(rec, [e.flag, "layer_error"], f"error: {e}")
        content = (resp.get("message") or {}).get("content", "")
        raw = content if isinstance(content, str) else repr(content)
        if resp.get("done_reason") == "length":
            return self._human(rec, ["llm_output_truncated", "layer_error"],
                               f"model hit num_predict={self.num_predict}", raw)
        pec = resp.get("prompt_eval_count")
        if isinstance(pec, int) and pec >= self.num_ctx - 8:
            return self._human(rec, ["llm_context_truncated", "layer_error"],
                               f"prompt {pec} tokens >= num_ctx {self.num_ctx}: model did not see it all", raw)
        try:
            reply = parse_reply(raw)
        except (ValueError, json.JSONDecodeError) as e:
            return self._human(rec, ["llm_parse_error", "layer_error"], f"unparseable reply: {e}", raw)

        crit = reply["criteria"]
        violated = [k for k in CRITERIA_KEYS if crit[k]["assessment"] == "violates"]
        summary = ",".join(f"{k[:3]}={crit[k]['assessment'][0]}" for k in CRITERIA_KEYS)
        if not violated:
            flag = "llm_unclear" if any(crit[k]["assessment"] == "unclear" for k in CRITERIA_KEYS) \
                else "llm_no_violation"
            return self._human(rec, [flag], f"verdict={reply['verdict']} {summary}")
        if reply["verdict"] != "exclude":
            return self._human(rec, ["llm_inconsistent"],
                               f"violates {violated} but verdict={reply['verdict']} {summary}", raw)
        bad_spec = [k for k in violated if k in unspecified(criteria)]
        if bad_spec:
            return self._human(rec, ["llm_violates_unspecified"],
                               f"'violates' on criteria the review leaves unspecified: {bad_spec}", raw)
        for k in violated:
            q = crit[k]["abstract_quote"]
            checks = [quote_check(q, source) for source in sources]
            why = checks[0] if all(checks) else None
            if why:
                return self._human(rec, [why], f"{k} violates but abstract quote failed ({why}): "
                                               f"{q[:120]!r}", raw)
            why = quote_check(crit[k]["rule_quote"], verbatim)
            if why:
                why = {"llm_missing_quote": "llm_missing_rule_quote",
                       "llm_quote_not_found": "llm_rule_quote_not_found"}.get(why, why)
                return self._human(rec, [why], f"{k} violates but rule quote failed ({why})", raw)
        ev = "; ".join(f"{k}: {crit[k]['abstract_quote'][:100]!r}" for k in violated)
        return make(rec, LAYER, "EXCLUDE", reason=f"violates {ev} | {summary}"[:500],
                    flags=["llm_violation_verified"], model=self.model, protocol_sha=self.protocol_sha)

    def decide(self, records: list[Record], criteria: Criteria) -> list[Decision]:
        out = []
        for rec in records:
            try:
                out.append(self.decide_one(rec, criteria))
            except Exception as e:                # contract: any error -> HUMAN, never EXCLUDE
                out.append(make(rec, LAYER, "HUMAN", reason=f"error: {type(e).__name__}: {e}"[:300],
                                flags=["layer_error"], model=self.model, protocol_sha=self.protocol_sha))
        return out
