import hashlib
import json
import os
import re
import time
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from ssl import SSLError
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


GATEWAY_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
GENERATION_MODEL = "deepseek/deepseek-v4.1-flash"
EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
AKGC_ROLES = frozenset({"baseline", "proposed", "semantic-validator", "acronyms", "entity-linker"})
EVALUATION_ROLES = frozenset({
    "triplet-evaluator", "pair-judge-order-1", "pair-judge-order-2",
    "faithfulness-by-sentence", "faithfulness-statements", "faithfulness-verdicts",
    "scholarly-question-review",
})
REASONING_TOKEN_RESERVE = 1024
HIGH_EVALUATION_MIN_TOKENS = 16_000
HIGH_EVALUATION_MAX_TOKENS = 32_000
HIGH_EVALUATION_TIMEOUT_SECONDS = 180
ROOT = Path(__file__).resolve().parents[1]
OPEN_CODE_LOCK = Lock()
next_open_code_request = 0.0


class GatewayError(RuntimeError):
    pass


class GatewayTimeout(GatewayError):
    pass


def settings():
    values = {}
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and re.fullmatch(r"\s*[A-Z][A-Z_0-9]*\s*", name):
                values[name.strip()] = value.strip().strip("\"'")
    return {**values, **os.environ}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pace_open_code(interval):
    global next_open_code_request
    while True:
        with OPEN_CODE_LOCK:
            now = time.monotonic()
            wait = next_open_code_request - now
            if wait <= 0:
                next_open_code_request = now + interval
                return
        time.sleep(wait)


def defer_open_code(delay):
    global next_open_code_request
    with OPEN_CODE_LOCK:
        next_open_code_request = max(next_open_code_request, time.monotonic() + delay)


def request_json(endpoint, payload, headers, *, open_code_interval=1.0):
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    is_open_code = endpoint.startswith("https://opencode.ai/")
    long_completion = (is_open_code and payload.get("reasoning_effort") in {"low", "high"}
                       and payload.get("max_tokens", 0) >= HIGH_EVALUATION_MIN_TOKENS)
    timeout = HIGH_EVALUATION_TIMEOUT_SECONDS if long_completion else 100
    for attempt in range(4):
        if is_open_code:
            pace_open_code(open_code_interval)
        delay = 2 ** (attempt + 1)
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                try:
                    detail = json.loads(error.read()).get("error", {})
                    code = detail.get("type") or detail.get("code")
                except (ValueError, AttributeError):
                    code = None
                if not isinstance(code, str) or not re.fullmatch(r"[\w.:-]{1,60}", code):
                    code = "unspecified"
                raise GatewayError(f"HTTP {error.code} ({code})") from None
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = max(delay, int(retry_after) if is_open_code and error.code == 429
                            else min(int(retry_after), 60))
            if is_open_code and error.code == 429:
                defer_open_code(delay)
                print(f"OpenCode HTTP 429, cooldown {delay}s", flush=True)
        except (TimeoutError, URLError, SSLError, RemoteDisconnected, IncompleteRead) as error:
            timed_out = isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)
            if long_completion and timed_out:
                raise GatewayTimeout(f"OpenCode completion timed out after {timeout}s") from None
            if attempt == 3:
                raise GatewayError(f"Network failure ({type(error).__name__})") from None
        time.sleep(delay)
    raise AssertionError("Retry loop exhausted")


def parse_json(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    return json.loads(fenced.group(1) if fenced else text)


class Gateways:
    def __init__(self, cache_dir, *, open_code_interval=1.2, reasoning_effort=None):
        if reasoning_effort not in {None, "low", "high", "none"}:
            raise ValueError("Supported reasoning effort: low, high, or none")
        self.config = settings()
        self.cache_dir = cache_dir
        self.generation_model = GENERATION_MODEL
        self.transport_model = "deepseek-v4.1-flash"
        self.open_code_interval = open_code_interval
        self._effort_override = reasoning_effort
        self.session = f"ses_{uuid4().hex}"

    def effort_for(self, role):
        if self._effort_override is not None:
            return self._effort_override
        return "low" if role in AKGC_ROLES else "high"

    def completion_token_allowance(self, role, requested):
        effort = self.effort_for(role)
        if (role == "semantic-validator" and effort != "none") or (role in EVALUATION_ROLES and effort == "high"):
            total = min(max(requested + REASONING_TOKEN_RESERVE, HIGH_EVALUATION_MIN_TOKENS),
                        HIGH_EVALUATION_MAX_TOKENS)
            return total - REASONING_TOKEN_RESERVE
        return requested

    def chat(self, role, instruction, payload, *, max_tokens=1400, temperature=0.1, top_p=0.5):
        request = {
            "model": self.transport_model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "max_tokens": max_tokens,
        }
        effort = self.effort_for(role)
        if effort != "none":
            # DeepSeek includes reasoning tokens in the completion budget.
            max_tokens = self.completion_token_allowance(role, max_tokens)
            request.update(max_tokens=max_tokens + REASONING_TOKEN_RESERVE, thinking={"type": "enabled"},
                           reasoning_effort=effort)
        else:
            request.update(temperature=temperature, thinking={"type": "disabled"})
            if top_p is not None:
                request["top_p"] = top_p
        endpoint = self.config["OPENCODE_BASE_URL"]
        if not endpoint.startswith("https://opencode.ai/"):
            raise GatewayError("Unexpected OpenCode endpoint")
        response = self._cached_request(role, endpoint, request, {
            "Authorization": "Bearer " + self.config["OPENCODE_API_KEY"],
            "User-Agent": GATEWAY_USER_AGENT,
            "x-opencode-session": self.session,
        })
        try:
            choice = response["choices"][0]
            return choice["message"]["content"] or "", choice.get("finish_reason")
        except (KeyError, IndexError, TypeError):
            raise GatewayError("Invalid chat response") from None

    def embeddings(self, texts):
        endpoint = "https://openrouter.ai/api/v1/embeddings"
        result = self._cached_request("embeddings", endpoint, {
            "model": EMBEDDING_MODEL, "input": texts,
        }, {"Authorization": "Bearer " + self.config["EMBEDDING_API_KEY"]})
        rows = sorted(result["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise GatewayError("Missing or duplicate embeddings")
        return [row["embedding"] for row in rows]

    def _cached_request(self, role, endpoint, request, headers):
        key = hashlib.sha256(
            json.dumps([endpoint, request], sort_keys=True).encode()
        ).hexdigest()
        path = self.cache_dir / role / f"{key}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        response = request_json(endpoint, request, headers, open_code_interval=self.open_code_interval)
        if "error" in response:
            raise GatewayError("Gateway returned an error response")
        save_json(path, response)
        return response
