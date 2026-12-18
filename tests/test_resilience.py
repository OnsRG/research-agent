import pytest

from src import resilience
from src.resilience import DailyLimitError, classify_error, invoke_with_retries, retry_after_seconds

GROQ_TPM = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
            "Limit 8000, Used 7650, Requested 1200. Please try again in 6.375s.")
GROQ_TPD = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): "
            "Limit 200000, Used 198830, Requested 1500. Please try again in 12m3.456s.")


def test_retry_after_parsing():
    assert retry_after_seconds(GROQ_TPM) == pytest.approx(6.375)
    assert retry_after_seconds(GROQ_TPD) == pytest.approx(12 * 60 + 3.456)
    assert retry_after_seconds("please try again in 250ms") == pytest.approx(0.25)
    assert retry_after_seconds("retryDelay': '53s'") == 53.0
    assert retry_after_seconds("nothing here") is None


@pytest.mark.parametrize("message, expected", [
    (GROQ_TPM, "rate"),
    (GROQ_TPD, "daily"),
    ("400 Failed to parse tool call arguments as JSON", "bad_output"),
    ("Tool choice is none, but model called a tool", "bad_output"),
    ("401 Invalid API Key", "fatal"),
    ("RESOURCE_EXHAUSTED: Quota exceeded ... PerDay limit", "daily"),
    ("connection reset by peer", "other"),
])
def test_classify(message, expected):
    assert classify_error(RuntimeError(message)) == expected


class Flaky:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def invoke(self, payload):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(resilience, "_sleep", lambda s: sleeps.append(s))
    return sleeps


def test_rate_limit_waits_then_succeeds(no_sleep):
    flaky = Flaky([RuntimeError(GROQ_TPM)])
    assert invoke_with_retries(flaky, "hi") == "ok"
    assert flaky.calls == 2 and no_sleep[0] == pytest.approx(7.375)


def test_bad_output_is_retried():
    flaky = Flaky([RuntimeError("Failed to parse tool call arguments as JSON")] * 2)
    assert invoke_with_retries(flaky, "hi") == "ok" and flaky.calls == 3


def test_daily_limit_raises_immediately_without_retrying():
    flaky = Flaky([RuntimeError(GROQ_TPD)])
    with pytest.raises(DailyLimitError):
        invoke_with_retries(flaky, "hi")
    assert flaky.calls == 1


def test_auth_error_is_not_retried():
    flaky = Flaky([RuntimeError("401 Invalid API Key")] * 5)
    with pytest.raises(RuntimeError):
        invoke_with_retries(flaky, "hi")
    assert flaky.calls == 1


def test_gives_up_after_all_attempts():
    flaky = Flaky([RuntimeError(GROQ_TPM)] * 10)
    with pytest.raises(RuntimeError):
        invoke_with_retries(flaky, "hi", attempts=3)
    assert flaky.calls == 3


def test_pacer_makes_calls_wait_for_the_token_budget(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(resilience.time, "time", lambda: clock["now"])
    monkeypatch.setattr(resilience, "_sleep", lambda s: clock.__setitem__("now", clock["now"] + s))
    monkeypatch.setenv("GROQ_TPM_LIMIT", "1000")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    resilience._pacers.clear()

    big = "x" * 1800                                    # about 560 + 600 tokens -> capped at 900
    flaky = Flaky([])
    invoke_with_retries(flaky, big)
    t_after_first = clock["now"]
    invoke_with_retries(flaky, big)                     # does not fit in the same minute -> must wait
    assert clock["now"] - t_after_first >= 59
