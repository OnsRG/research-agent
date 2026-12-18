"""
Making LLM calls survive free-tier limits.

1. Pacing   : optional tokens-per-minute budget (set GROQ_TPM_LIMIT=7000 in .env) so that
              parallel workers wait their turn instead of all hitting HTTP 429 together.
2. Retries  : rate limit (429)  -> wait the time the API asks for, then retry
              bad JSON from the model (400 "failed to parse tool call") -> retry
              network blips -> short backoff
3. Daily cap: when the DAY's quota is used up, retrying is pointless. We raise DailyLimitError so
              callers stop cleanly (the eval runner saves its progress and tells you to resume tomorrow).
"""
import os
import re
import threading
import time
from collections import defaultdict


def _sleep(seconds: float) -> None:
    """All waiting in this module goes through here (tests replace it, so retries cost no time)."""
    time.sleep(seconds)


class DailyLimitError(RuntimeError):
    """The provider's daily quota is used up. Retrying will not help; try again tomorrow."""


# ---------------------------------------------------------------- reading error messages

_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def retry_after_seconds(text: str) -> float | None:
    """Parse 'Please try again in 1m23.4s' / 'retry in 53.2s' / "retryDelay: '53s'". None if absent."""
    match = re.search(r"(?:try again|retry) in\s+([0-9hms.\s]{1,30})", text, re.I)
    if match:
        parts = re.findall(r"([0-9.]+)\s*(ms|h|m|s)", match.group(1))
        if parts:
            return sum(float(number) * _UNITS[unit] for number, unit in parts)
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([0-9.]+)s", text)
    return float(match.group(1)) if match else None


def classify_error(error: Exception) -> str:
    """Return 'daily' | 'rate' | 'fatal' | 'bad_output' | 'other'."""
    text = f"{type(error).__name__} {error}".lower()
    status = getattr(error, "status_code", None)
    mentions_limit = "limit" in text or "quota" in text
    if mentions_limit and any(k in text for k in ("per day", "perday", "(tpd)", "(rpd)", "daily")):
        return "daily"
    if status == 429 or any(k in text for k in ("rate limit", "rate_limit", "too many requests",
                                                "resource_exhausted", "quota")):
        return "rate"
    if status in (401, 403) or any(k in text for k in ("invalid api key", "invalid_api_key", "unauthorized",
                                                       "api key not valid", "permission denied")):
        return "fatal"
    if any(k in text for k in ("failed to parse tool call", "tool_use_failed", "tool choice is none",
                               "failed to call a function", "json_validate_failed", "invalid json",
                               "output_parsing")):
        return "bad_output"
    return "other"


# ---------------------------------------------------------------- pacing (tokens per minute)

class _Pacer:
    def __init__(self):
        self.lock = threading.Lock()
        self.events: list[list[float]] = []      # [timestamp, tokens]

    def wait(self, limit: int, estimate: int) -> list[float]:
        estimate = min(estimate, int(limit * 0.9))          # one call can never need more than the limit
        while True:
            with self.lock:
                now = time.time()
                self.events = [e for e in self.events if now - e[0] < 60]
                if sum(e[1] for e in self.events) + estimate <= limit:
                    event = [now, float(estimate)]
                    self.events.append(event)
                    return event
                pause = 60 - (now - self.events[0][0]) + 0.5
            _sleep(max(0.5, pause))


_pacers: dict[tuple[str, str], _Pacer] = defaultdict(_Pacer)


def tpm_limit(provider: str) -> int:
    try:
        return int(os.getenv(f"{provider.upper()}_TPM_LIMIT", "0") or 0)
    except ValueError:
        return 0


def estimate_tokens(payload) -> int:
    """Rough size of a request (about 3.2 characters per token) plus room for the answer."""
    if isinstance(payload, str):
        chars = len(payload)
    elif isinstance(payload, list):
        chars = sum(len(str(getattr(m, "content", m))) for m in payload)
    else:
        chars = 4000
    return int(chars / 3.2) + 600


def _total_tokens(result) -> int | None:
    message = result.get("raw") if isinstance(result, dict) else result
    usage = getattr(message, "usage_metadata", None) or {}
    return usage.get("total_tokens")


# ---------------------------------------------------------------- the main wrapper

def _delay(kind: str, error: Exception, attempt: int, who: str) -> float:
    if kind == "rate":
        wait = retry_after_seconds(str(error))
        if wait is not None and wait > 120:               # minutes-long wait = a daily/hourly cap
            raise DailyLimitError(f"{who}: quota exhausted (the API asks to wait {wait / 60:.0f} min).") from error
        return min((wait if wait is not None else 5.0 * attempt) + 1.0, 90.0)
    if kind == "bad_output":
        return 0.5
    return 2.0 ** attempt


def invoke_with_retries(runnable, payload, *, role: str = "default", attempts: int = 4):
    """runnable.invoke(payload) with pacing, retries and clean daily-limit handling."""
    from src.llm import llm_info                           # local import avoids a circular import
    provider, model = llm_info(role)
    who = f"{provider}/{model}"
    limit = tpm_limit(provider)
    estimate = estimate_tokens(payload)

    for attempt in range(1, attempts + 1):
        event = _pacers[(provider, model)].wait(limit, estimate) if limit else None
        try:
            result = runnable.invoke(payload)
        except Exception as error:
            kind = classify_error(error)
            if kind == "daily":
                raise DailyLimitError(f"{who}: daily quota used up. Resume tomorrow "
                                      f"(or switch model/provider in .env). Details: {str(error)[:200]}") from error
            if kind == "fatal" or attempt == attempts or (kind == "other" and attempt >= 2):
                raise
            _sleep(_delay(kind, error, attempt, who))
            continue
        total = _total_tokens(result)
        if event is not None and total:
            event[1] = float(total)                        # replace the estimate with the real count
        return result
