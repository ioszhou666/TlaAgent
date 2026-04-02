import json
import os
import random
import time
import socket
import re
import urllib.request
import urllib.error
import urllib.parse
import http.client
import ssl
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .utils import utc_now


class LLMError(Exception):
    pass


@dataclass
class LLMConfig:
    mode: str = "api"  # api or mock
    base_url: str = "https://api.openai.com"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 2000
    timeout: int = 60

    @classmethod
    def from_env(
        cls,
        mode: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> "LLMConfig":
        def pick(name: str, override: Optional[Any], default: Any) -> Any:
            if override is not None:
                return override
            env = os.getenv(name)
            return env if env is not None and env != "" else default

        return cls(
            mode=pick("TLA_AGENT_LLM_MODE", mode, "api"),
            base_url=pick("TLA_AGENT_BASE_URL", base_url, "https://api.openai.com"),
            api_key=pick("TLA_AGENT_API_KEY", api_key, ""),
            model=pick("TLA_AGENT_MODEL", model, "gpt-4o-mini"),
            temperature=float(pick("TLA_AGENT_TEMPERATURE", temperature, 0.0)),
            max_tokens=int(pick("TLA_AGENT_MAX_TOKENS", max_tokens, 2000)),
            timeout=int(pick("TLA_AGENT_TIMEOUT", timeout, 60)),
        )


class LLMClient:
    def __init__(self, config: LLMConfig, logger: Optional[Any] = None):
        self.config = config
        self.logger = logger
        self._last_reply_meta: Dict[str, Any] = {}

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        started = time.time()
        self._last_reply_meta = {}
        prompt_record = {
            "timestamp": utc_now(),
            "mode": self.config.mode,
            "base_url": self.config.base_url,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        if self.logger:
            self.logger.log_llm_prompt(prompt_record)

        try:
            if self.config.mode == "mock":
                response = self._mock_response(user_prompt)
            else:
                response = self._chat_api(system_prompt, user_prompt)
            reply_record = {
                "timestamp": utc_now(),
                "status": "ok",
                "duration_ms": int((time.time() - started) * 1000),
                "response": response,
            }
            if self._last_reply_meta:
                reply_record["api_meta"] = self._last_reply_meta
            if self.logger:
                self.logger.log_llm_reply(reply_record)
            return response
        except Exception as e:
            err_record = {
                "timestamp": utc_now(),
                "status": "error",
                "duration_ms": int((time.time() - started) * 1000),
                "error": repr(e),
            }
            if self._last_reply_meta:
                err_record["api_meta"] = self._last_reply_meta
            if self.logger:
                self.logger.log_llm_reply(err_record)
            if isinstance(e, LLMError):
                raise
            raise LLMError(f"Unexpected LLM client error: {e}") from e

    def _chat_api(self, system_prompt: str, user_prompt: str) -> str:
        if not self.config.api_key:
            raise LLMError("LLM API key is missing for api mode")

        base = self.config.base_url.rstrip("/")
        if base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        semantic_attempts = int(os.getenv("TLA_AGENT_API_SEMANTIC_ATTEMPTS", "3"))
        if semantic_attempts <= 0:
            semantic_attempts = 1_000_000
        configured_max_tokens = int(self.config.max_tokens)
        use_max_tokens = configured_max_tokens > 0
        force_final_suffix = (
            "\n\nIMPORTANT: The previous completion had no final answer."
            " Return only the final answer now."
            " Do not include hidden reasoning."
            " Prefer concise JSON."
        )
        model_chain = self._model_chain()
        last_meta: Dict[str, Any] = {}
        last_api_error: Optional[LLMError] = None

        for model_idx, model_name in enumerate(model_chain):
            prompt = user_prompt
            max_tokens = configured_max_tokens if use_max_tokens else None
            model_failed = False

            for semantic_attempt in range(1, semantic_attempts + 1):
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": self.config.temperature,
                }
                if use_max_tokens and max_tokens is not None:
                    payload["max_tokens"] = max_tokens

                try:
                    parsed = self._post_json(url, headers, payload)
                except LLMError as e:
                    last_api_error = e
                    if model_idx + 1 < len(model_chain) and self._is_retryable_api_error(str(e)):
                        self._last_reply_meta = {
                            "requested_model": model_name,
                            "fallback_to_model": model_chain[model_idx + 1],
                            "fallback_reason": str(e),
                            "semantic_attempt": semantic_attempt,
                        }
                        model_failed = True
                        break
                    raise

                content, reasoning_content, meta = self._extract_text_and_meta(parsed)
                meta["requested_model"] = model_name
                meta["semantic_attempt"] = semantic_attempt
                meta["max_tokens"] = max_tokens
                last_meta = meta
                self._last_reply_meta = dict(meta)
                if content.strip():
                    return content

                recovered = self._extract_recoverable_content(reasoning_content)
                if recovered:
                    self._last_reply_meta = {
                        **meta,
                        "response_source": "reasoning_content_fallback",
                    }
                    return recovered

                if semantic_attempt >= semantic_attempts:
                    break

                finish = str(meta.get("finish_reason") or "")
                if finish == "length" and use_max_tokens and max_tokens is not None:
                    max_tokens = max_tokens * 2
                    prompt = user_prompt + force_final_suffix
                    continue

                prompt = user_prompt + force_final_suffix

            if model_failed:
                continue

            # Model answered but produced no usable final content; optionally try fallback model.
            if model_idx + 1 < len(model_chain):
                self._last_reply_meta = {
                    **last_meta,
                    "empty_content_after_retries": True,
                    "fallback_to_model": model_chain[model_idx + 1],
                }
                continue

            self._last_reply_meta = {
                **last_meta,
                "empty_content_after_retries": True,
            }
            return ""

        if last_api_error is not None:
            raise last_api_error
        self._last_reply_meta = {
            **last_meta,
            "empty_content_after_retries": True,
        }
        return ""

    def _post_json(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None
        raw = ""
        current_url = url
        attempt = 1
        redirects = 0
        max_attempts = max(1, int(os.getenv("TLA_AGENT_API_MAX_ATTEMPTS", "5")))
        backoff_base = max(0.0, float(os.getenv("TLA_AGENT_API_BACKOFF_BASE_SECONDS", "1.5")))
        backoff_cap = max(backoff_base, float(os.getenv("TLA_AGENT_API_BACKOFF_MAX_SECONDS", "20")))
        backoff_jitter = max(0.0, float(os.getenv("TLA_AGENT_API_BACKOFF_JITTER_SECONDS", "0.4")))
        max_redirects = int(os.getenv("TLA_AGENT_MAX_REDIRECTS", "3"))
        if max_redirects < 0:
            max_redirects = 0

        while attempt <= max_attempts:
            req = urllib.request.Request(current_url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                last_err = None
                break
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308):
                    location = e.headers.get("Location") if e.headers else None
                    if location and redirects < max_redirects:
                        current_url = urllib.parse.urljoin(current_url, location)
                        redirects += 1
                        continue
                details = e.read().decode("utf-8") if e.fp else ""
                if self._is_retryable_http_status(e.code) and attempt < max_attempts:
                    retry_after = self._retry_after_seconds(e.headers.get("Retry-After") if e.headers else None)
                    delay = self._compute_backoff_seconds(attempt, backoff_base, backoff_cap, backoff_jitter)
                    if retry_after is not None:
                        delay = max(delay, retry_after)
                    time.sleep(delay)
                    last_err = e
                    attempt += 1
                    continue
                raise LLMError(f"LLM HTTP error: {e.code} {e.reason}. {details}")
            except (
                urllib.error.URLError,
                http.client.IncompleteRead,
                TimeoutError,
                socket.timeout,
                ssl.SSLError,
                ConnectionResetError,
            ) as e:
                if attempt < max_attempts:
                    delay = self._compute_backoff_seconds(attempt, backoff_base, backoff_cap, backoff_jitter)
                    time.sleep(delay)
                    last_err = e
                    attempt += 1
                    continue
                raise LLMError(f"LLM request failed: {e}")

        if last_err is not None:
            raise LLMError(f"LLM request failed after retries: {last_err}")

        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMError(f"Unexpected LLM response format: {e}")

    def _model_chain(self) -> List[str]:
        models: List[str] = [self.config.model]
        raw_fallback = os.getenv("TLA_AGENT_FALLBACK_MODELS", "")
        for token in raw_fallback.split(","):
            model = token.strip()
            if model and model not in models:
                models.append(model)
        return models

    def _is_retryable_http_status(self, status_code: int) -> bool:
        return status_code in {408, 409, 425, 429} or status_code >= 500

    def _retry_after_seconds(self, value: Optional[str]) -> Optional[float]:
        if not value:
            return None
        try:
            delay = float(value.strip())
            if delay >= 0:
                return delay
        except Exception:
            return None
        return None

    def _compute_backoff_seconds(
        self,
        attempt: int,
        base: float,
        cap: float,
        jitter: float,
    ) -> float:
        exp_delay = base * (2 ** max(0, attempt - 1))
        bounded = min(cap, exp_delay)
        if jitter <= 0:
            return bounded
        return bounded + random.uniform(0, jitter)

    def _is_retryable_api_error(self, msg: str) -> bool:
        text = msg.lower()
        retryable_tokens = (
            "llm request failed",
            "timed out",
            "timeout",
            "connection reset",
            "temporarily unavailable",
            "unexpected_eof_while_reading",
            "http error: 429",
            "http error: 500",
            "http error: 502",
            "http error: 503",
            "http error: 504",
        )
        return any(token in text for token in retryable_tokens)

    def _extract_text_and_meta(self, parsed: Dict[str, Any]) -> tuple[str, str, Dict[str, Any]]:
        try:
            choice = (parsed.get("choices") or [])[0]
        except Exception as e:
            raise LLMError(f"Unexpected LLM response format: {e}")
        if not isinstance(choice, dict):
            raise LLMError("Unexpected LLM response format: malformed choice object")
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            message = {}
        content = self._to_text(message.get("content"))
        reasoning_content = self._to_text(message.get("reasoning_content"))
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
        if len(reasoning_content) > 1200:
            reasoning_preview = (
                reasoning_content[:600]
                + "\n...<truncated for log>...\n"
                + reasoning_content[-600:]
            )
        else:
            reasoning_preview = reasoning_content
        meta = {
            "model": parsed.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning_content),
            "reasoning_tokens": (
                ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
                if isinstance(usage, dict)
                else None
            ),
            "usage": usage,
            "reasoning_preview": reasoning_preview,
        }
        return content, reasoning_content, meta

    def _to_text(self, value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: List[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
                    else:
                        c = item.get("content")
                        if isinstance(c, str):
                            parts.append(c)
            return "".join(parts)
        return ""

    def _extract_recoverable_content(self, reasoning_content: str) -> str:
        if not reasoning_content:
            return ""
        text = reasoning_content.strip()
        if not text:
            return ""
        # Prefer strict JSON recovery first because downstream expects a JSON object.
        for block in self._iter_fenced_blocks(text):
            if not block:
                continue
            try:
                json.loads(block)
                return block
            except json.JSONDecodeError:
                pass

        raw_json = self._extract_json_object_candidate(text)
        if raw_json:
            return raw_json

        # Only recover TLA when a complete module block exists.
        for block in self._iter_fenced_blocks(text):
            module = self._extract_complete_module_block(block)
            if module:
                return module
        module = self._extract_complete_module_block(text)
        if module:
            return module

        return ""

    def _iter_fenced_blocks(self, text: str) -> List[str]:
        blocks: List[str] = []
        for m in re.finditer(r"```[^\n]*\n(.*?)```", text, flags=re.S):
            block = m.group(1).strip()
            if block:
                blocks.append(block)
        return blocks

    def _extract_json_object_candidate(self, text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return ""
        candidate = text[start : end + 1].strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            return ""

    def _extract_complete_module_block(self, text: str) -> str:
        if "MODULE" not in text:
            return ""
        header_re = re.compile(
            r"(?m)^\s*----\s*MODULE\s+[A-Za-z_][A-Za-z0-9_]*\s*----\s*$"
        )
        end_re = re.compile(r"(?m)^\s*====\s*$")
        def_re = re.compile(r"(?m)^\s*[A-Za-z_][A-Za-z0-9_]*\s*==")

        for hm in header_re.finditer(text):
            em = end_re.search(text, hm.end())
            if not em:
                continue
            block = text[hm.start() : em.end()].strip()
            if def_re.search(block):
                return block
        return ""

    def _mock_response(self, user_prompt: str) -> str:
        spec = (
            "---- MODULE Spec ----\n"
            "EXTENDS Naturals\n\n"
            "VARIABLES x\n\n"
            "Init == x = 0\n"
            "Next == x' = x\n"
            "Spec == Init /\\ [][Next]_<<x>>\n\n"
            "====\n"
        )
        mock = {
            "structured_requirements": {
                "summary": "Mock requirements generated without LLM access",
                "state_vars": ["x"],
                "actions": ["Init", "Next"],
                "safety": ["x is always non-negative"],
                "liveness": [],
            },
            "assumptions": ["Mock mode enabled; spec may not match NL"],
            "module_name": "Spec",
            "constants": {},
            "invariants": [],
            "properties": [],
            "tla_spec": spec,
        }
        return json.dumps(mock, indent=2)
