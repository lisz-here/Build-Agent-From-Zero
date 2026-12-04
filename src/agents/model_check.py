from __future__ import annotations

import argparse
import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
from urllib.parse import urlparse

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class CheckConfig:
    base_url: str
    api_key: str
    model: str
    api: str
    timeout: float
    skip_model_list: bool
    system_prompt: str


def _nonempty(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _load_model_test_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML configuration in {path}: {exc}") from exc

    model_test_config = config.get("model-test", {})
    if not isinstance(model_test_config, dict):
        raise ValueError(
            f"Configuration section [model-test] must be a table: {path}"
        )
    return model_test_config


def resolve_check_config(args: argparse.Namespace) -> CheckConfig:
    model_test_config = _load_model_test_config(args.config)
    base_url = (
        _nonempty(args.base_url)
        or _nonempty(os.getenv("OPENAI_BASE_URL"))
        or _nonempty(model_test_config.get("base_url"))
    )
    api_key = (
        _nonempty(args.api_key)
        or _nonempty(os.getenv("OPENAI_API_KEY"))
        or _nonempty(model_test_config.get("api_key"))
    )
    model = (
        _nonempty(args.model)
        or _nonempty(os.getenv("AGENTS_MODEL"))
        or _nonempty(os.getenv("OPENAI_MODEL"))
        or _nonempty(model_test_config.get("model"))
    )

    missing = [
        name
        for name, value in (
            ("base URL", base_url),
            ("API key", api_key),
            ("model ID", model),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            "Missing "
            + ", ".join(missing)
            + ". Set CLI options, environment variables, or [model-test] in the config file."
        )

    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(
            f"Invalid base URL: {base_url!r}. Expected an http(s) URL, usually ending in /v1."
        )

    api = args.api or _nonempty(model_test_config.get("api")) or "chat"
    if api not in {"chat", "responses"}:
        raise ValueError("[model-test].api must be 'chat' or 'responses'.")
    timeout = args.timeout
    if timeout is None:
        timeout = float(model_test_config.get("timeout", 30))
    if timeout <= 0:
        raise ValueError("Timeout must be greater than zero.")

    return CheckConfig(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        api=api,
        timeout=timeout,
        skip_model_list=(
            bool(model_test_config.get("skip_model_list", False))
            or args.skip_model_list
        ),
        system_prompt=str(
            model_test_config.get("system_prompt", "You are a helpful assistant.")
        ).strip(),
    )


def _mask_api_key(api_key: str) -> str:
    if api_key.upper() == "EMPTY":
        return "EMPTY"
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:3]}...{api_key[-4:]}"


def _response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text.strip()

    choices = getattr(response, "choices", None)
    if choices:
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if isinstance(content, str):
            return content.strip()
    return ""


def _status_hint(status_code: int) -> str:
    if status_code in {401, 403}:
        return "API Key 无效、已过期，或没有访问该服务/模型的权限。"
    if status_code == 404:
        return "Base URL、接口路径或 Model ID 不存在。请确认 Base URL 通常包含 /v1。"
    if status_code == 429:
        return "请求频率、余额或配额受限。"
    if 500 <= status_code:
        return "模型服务端异常，请检查服务日志。"
    return "服务已响应，但拒绝了请求；请查看下方原始错误。"


def _print_request_error(exc: Exception) -> None:
    if isinstance(exc, APITimeoutError):
        print("[FAIL] 请求超时：服务不可达、模型启动较慢，或 timeout 设置过短。")
    elif isinstance(exc, APIConnectionError):
        print("[FAIL] 无法连接服务：请检查 Base URL、网络、DNS、TLS 和服务进程。")
    elif isinstance(exc, APIStatusError):
        print(f"[FAIL] HTTP {exc.status_code}: {_status_hint(exc.status_code)}")
    else:
        print(f"[FAIL] 请求失败：{type(exc).__name__}")
    print(f"       {exc}")


def check_model(
    config: CheckConfig,
    *,
    client_factory: Callable[..., Any] = OpenAI,
) -> bool:
    print("Model endpoint check")
    print(f"  Base URL : {config.base_url}")
    print(f"  API Key  : {_mask_api_key(config.api_key)}")
    print(f"  Model ID : {config.model}")
    print(f"  API mode : {config.api}")

    client = client_factory(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.timeout,
        max_retries=0,
    )

    if not config.skip_model_list:
        try:
            started = perf_counter()
            models = client.models.list()
            model_ids = {item.id for item in models.data}
            elapsed = perf_counter() - started
            if config.model in model_ids:
                print(f"[PASS] /models 可访问，已找到 Model ID（{elapsed:.2f}s）。")
            else:
                print(
                    f"[WARN] /models 可访问，但返回的 {len(model_ids)} 个模型中没有 "
                    f"{config.model!r}（{elapsed:.2f}s）。"
                )
                print("       仍将发送实际请求，因为部分兼容服务不会列出别名或全部模型。")
        except Exception as exc:
            print(f"[WARN] /models 检查未通过：{exc}")
            print("       仍将发送实际请求，实际生成请求是最终判断依据。")

    try:
        started = perf_counter()
        if config.api == "responses":
            response = client.responses.create(
                model=config.model,
                input="Reply with exactly: OK",
            )
        else:
            response = client.chat.completions.create(
                model=config.model,
                messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            )
        elapsed = perf_counter() - started
    except Exception as exc:
        _print_request_error(exc)
        return False

    text = _response_text(response)
    print(f"[PASS] 模型请求成功（{elapsed:.2f}s）。")
    if text:
        single_line = " ".join(text.splitlines())
        print(f"  Response : {single_line[:200]}")
    else:
        print("  Response : 请求成功，但响应中没有可显示的文本。")
    return True


def _stream_chat_completion(
    client: Any,
    config: CheckConfig,
    messages: list[dict[str, str]],
) -> str:
    request_messages = list(messages)
    if config.system_prompt:
        request_messages.insert(
            0, {"role": "system", "content": config.system_prompt}
        )
    stream = client.chat.completions.create(
        model=config.model,
        messages=request_messages,
        stream=True,
    )
    parts: list[str] = []
    for chunk in stream:
        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        content = getattr(getattr(choices[0], "delta", None), "content", None)
        if isinstance(content, str) and content:
            print(content, end="", flush=True)
            parts.append(content)
    return "".join(parts)


def _stream_responses_completion(
    client: Any,
    config: CheckConfig,
    messages: list[dict[str, str]],
) -> str:
    request: dict[str, Any] = {
        "model": config.model,
        "input": messages,
        "stream": True,
    }
    if config.system_prompt:
        request["instructions"] = config.system_prompt
    stream = client.responses.create(**request)
    parts: list[str] = []
    for event in stream:
        if getattr(event, "type", None) != "response.output_text.delta":
            continue
        delta = getattr(event, "delta", None)
        if isinstance(delta, str) and delta:
            print(delta, end="", flush=True)
            parts.append(delta)
    return "".join(parts)


def _print_connection_info(config: CheckConfig) -> None:
    print(f"Base URL: {config.base_url}")
    print(f"Model: {config.model}")
    print(f"API mode: {config.api}")


def terminal_chat(
    config: CheckConfig,
    *,
    initial_prompt: str = "",
    client_factory: Callable[..., Any] = OpenAI,
) -> None:
    client = client_factory(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.timeout,
        max_retries=0,
    )
    messages: list[dict[str, str]] = []
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    session = (
        PromptSession(history=InMemoryHistory(), enable_history_search=True)
        if interactive
        else None
    )
    prompt = initial_prompt.strip()

    print("\nChat ready. Commands: /clear, /info, /exit.")
    while prompt or interactive:
        if not prompt:
            try:
                prompt = (
                    session.prompt("You: ").strip()
                    if session is not None
                    else input("You: ").strip()
                )
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                return

        command = prompt.casefold()
        if command in {"/exit", "/quit"}:
            print("Bye.")
            return
        if command == "/clear":
            messages.clear()
            print("Conversation cleared.")
            prompt = ""
            continue
        if command == "/info":
            _print_connection_info(config)
            prompt = ""
            continue

        messages.append({"role": "user", "content": prompt})
        print("Assistant: ", end="", flush=True)
        try:
            if config.api == "responses":
                response = _stream_responses_completion(client, config, messages)
            else:
                response = _stream_chat_completion(client, config, messages)
            print()
        except KeyboardInterrupt:
            print("\nRequest cancelled.")
            messages.pop()
            prompt = ""
            continue
        except Exception as exc:
            print()
            _print_request_error(exc)
            messages.pop()
            prompt = ""
            continue

        if response:
            messages.append({"role": "assistant", "content": response})
        else:
            print("[WARN] 响应中没有文本内容。")
            messages.pop()
        prompt = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test an OpenAI-compatible Base URL, API key, and model ID, then chat."
        )
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="First chat message. If omitted on a terminal, enter interactive mode.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"TOML config path (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1.")
    parser.add_argument("--api-key", help="API key. Prefer OPENAI_API_KEY to avoid shell history.")
    parser.add_argument("--model", help="Model ID to test.")
    parser.add_argument(
        "--api",
        choices=("chat", "responses"),
        help="Request API. Defaults to [model-test].api, otherwise chat.",
    )
    parser.add_argument("--timeout", type=float, help="Request timeout in seconds.")
    parser.add_argument(
        "--skip-model-list",
        action="store_true",
        help="Skip GET /models and only send the generation request.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run connectivity checks and exit without starting a chat.",
    )
    return parser.parse_args(argv)


def main() -> None:
    try:
        args = parse_args()
        config = resolve_check_config(args)
        success = check_model(config)
    except (OSError, ValueError) as exc:
        print(f"[FAIL] 配置错误：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if not success:
        raise SystemExit(1)

    initial_prompt = " ".join(args.prompt).strip()
    if not args.check_only and (initial_prompt or sys.stdin.isatty()):
        terminal_chat(config, initial_prompt=initial_prompt)


if __name__ == "__main__":
    main()
