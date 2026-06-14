"""OpenAI-совместимый клиент со structured JSON outputs."""

from __future__ import annotations

import json
import os
import re
import warnings
from typing import Any, Type, TypeVar, get_args, get_origin

import httpx
from openai import OpenAI
from pydantic import BaseModel, TypeAdapter

try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass

warnings.filterwarnings("ignore", message="Unverified HTTPS request")

T = TypeVar("T")


def _api_key() -> str:
    for name in ("LLM_AUTH_TOKEN", "POLZA_AI_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(name)
        if val:
            return val
    return ""


def _make_openai_client() -> OpenAI:
    base = os.environ.get("LLM_BASE_URL")
    key = _api_key()
    if base:
        if not key:
            raise RuntimeError(
                "Задайте LLM_AUTH_TOKEN, POLZA_AI_API_KEY или OPENAI_API_KEY в .env"
            )
        timeout = float(os.environ.get("LLM_TIMEOUT", "200"))
        http = httpx.Client(verify=False, timeout=timeout)
        return OpenAI(api_key=key, base_url=base, http_client=http)
    if not key:
        raise RuntimeError("OPENAI_API_KEY или LLM_BASE_URL не заданы (см. .env.example)")
    return OpenAI(api_key=key)


def get_model() -> str:
    return os.environ.get("LLM_MODEL", "gpt-4.1-mini")


def get_embed_model() -> str:
    return os.environ.get("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")


_HARMONY_RE = re.compile(r"<\|[^|>]*\|>")


def _thinking_off_payload() -> dict:
    if os.environ.get("LLM_THINKING", "off").lower() in ("on", "1", "true", "yes"):
        return {}
    return {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_effort": "none",
    }


def _clean(text: str) -> str:
    text = _HARMONY_RE.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _extract_first_json(text: str):
    t = _clean(text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(t, i)
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"В ответе не найдено валидного JSON: {text[:300]!r}")


class _Completions:
    def __init__(self, client: OpenAI):
        self._c = client

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        response_model: Type[T],
        max_retries: int = 1,
        temperature: float = 0.0,
        with_completion: bool = False,
        **kw: Any,
    ) -> T:
        wrap_list = get_origin(response_model) is list
        if wrap_list:
            item_type = get_args(response_model)[0]
            adapter = TypeAdapter(list[item_type])
            item_schema = TypeAdapter(item_type).json_schema()
            schema = {
                "type": "object",
                "properties": {"items": {"type": "array", "items": item_schema}},
                "required": ["items"],
            }
        else:
            adapter = TypeAdapter(response_model)
            schema = adapter.json_schema()

        schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
        addendum = (
            f"\n\nОтвечай ОДНИМ валидным JSON-объектом по схеме:\n{schema_str}\n"
            "ТОЛЬКО JSON. Никакого текста до/после, никакого markdown."
        )
        if wrap_list:
            addendum += " Массив верни в поле `items`."

        msgs = [dict(m) for m in messages]
        sys_i = next((i for i, m in enumerate(msgs) if m["role"] == "system"), None)
        if sys_i is not None:
            msgs[sys_i]["content"] = msgs[sys_i]["content"] + addendum
        else:
            msgs.insert(0, {"role": "system", "content": addendum.lstrip()})

        thinking_kw = _thinking_off_payload()

        def _call(extra: dict):
            try:
                return self._c.chat.completions.create(
                    model=model,
                    messages=msgs,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    **extra,
                )
            except TypeError:
                safe = {k: v for k, v in extra.items() if k != "reasoning_effort"}
                return self._c.chat.completions.create(
                    model=model,
                    messages=msgs,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    **safe,
                )

        last_err: Exception | None = None
        raw = ""
        for _ in range(max_retries + 1):
            try:
                try:
                    resp = _call(thinking_kw)
                except Exception as sdk_err:
                    msg = str(sdk_err)
                    bad = (
                        "reasoning_effort" in msg
                        or "chat_template_kwargs" in msg
                        or "enable_thinking" in msg
                    )
                    if bad and thinking_kw:
                        thinking_kw = {}
                        resp = _call(thinking_kw)
                    else:
                        raise
                raw = resp.choices[0].message.content or ""
                obj = _extract_first_json(raw)
                if wrap_list and isinstance(obj, dict) and "items" in obj:
                    obj = obj["items"]
                result = adapter.validate_python(obj)
                if with_completion:
                    return result, resp
                return result
            except Exception as e:
                last_err = e
                msgs.append({"role": "assistant", "content": raw})
                msgs.append(
                    {
                        "role": "user",
                        "content": f"Невалидный ответ: {e}. Верни ТОЛЬКО корректный JSON.",
                    }
                )
        assert last_err is not None
        raise last_err


class _Chat:
    def __init__(self, client: OpenAI):
        self.completions = _Completions(client)


class JsonClient:
    def __init__(self, openai_client: OpenAI):
        self._c = openai_client
        self.chat = _Chat(openai_client)


def make_client() -> JsonClient:
    return JsonClient(_make_openai_client())


class _RawCompletions:
    def __init__(self, inner):
        self._inner = inner

    def create(self, **kw: Any):
        thinking = _thinking_off_payload()

        def _call(extra: dict):
            try:
                return self._inner.create(**kw, **extra)
            except TypeError:
                safe = {k: v for k, v in extra.items() if k != "reasoning_effort"}
                return self._inner.create(**kw, **safe)

        try:
            return _call(thinking)
        except Exception as e:
            msg = str(e)
            if (
                thinking
                and (
                    "reasoning_effort" in msg
                    or "chat_template_kwargs" in msg
                    or "enable_thinking" in msg
                )
            ):
                return _call({})
            raise


class _RawChat:
    def __init__(self, inner):
        self.completions = _RawCompletions(inner.completions)


class RawClient:
    def __init__(self, openai_client: OpenAI):
        self._c = openai_client
        self.chat = _RawChat(openai_client.chat)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._c, name)


def make_raw_client() -> RawClient:
    return RawClient(_make_openai_client())


PRICE_IN_PER_MTOK = float(os.environ.get("PRICE_IN_PER_MTOK", "0.14"))
PRICE_OUT_PER_MTOK = float(os.environ.get("PRICE_OUT_PER_MTOK", "0.28"))


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        prompt_tokens / 1e6 * PRICE_IN_PER_MTOK
        + completion_tokens / 1e6 * PRICE_OUT_PER_MTOK,
        6,
    )
