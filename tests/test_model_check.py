import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agents.model_check import (
    CheckConfig,
    _mask_api_key,
    _stream_chat_completion,
    check_model,
    resolve_check_config,
)


class _Models:
    data = [type("Model", (), {"id": "test-model"})()]


class _Client:
    def __init__(self, **_kwargs) -> None:
        self.models = type("ModelsAPI", (), {"list": lambda _self: _Models()})()
        message = type("Message", (), {"content": "OK"})()
        choice = type("Choice", (), {"message": message})()
        response = type("Response", (), {"choices": [choice]})()
        self.chat = type(
            "ChatAPI",
            (),
            {
                "completions": type(
                    "CompletionsAPI",
                    (),
                    {"create": lambda _self, **_kwargs: response},
                )()
            },
        )()


def _config() -> CheckConfig:
    return CheckConfig(
        base_url="http://localhost:8000/v1",
        api_key="key",
        model="test-model",
        api="chat",
        timeout=5,
        skip_model_list=False,
        system_prompt="Test system prompt.",
    )


class ResolveCheckConfigTests(TestCase):
    def test_cli_values_work_without_config_file(self) -> None:
        args = argparse.Namespace(
            config=Path("missing.toml"),
            base_url="http://localhost:8000/v1/",
            api_key="secret-key",
            model="test-model",
            api="chat",
            timeout=5,
            skip_model_list=False,
            prompt=[],
            check_only=False,
        )
        with patch.dict(os.environ, {}, clear=True):
            config = resolve_check_config(args)

        self.assertEqual(config.base_url, "http://localhost:8000/v1")
        self.assertEqual(config.model, "test-model")
        self.assertEqual(config.timeout, 5)

    def test_environment_overrides_config(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(
                '[model-test]\nbase_url = "http://config/v1"\napi_key = "config-key"\n'
                'model = "config-model"\n',
                encoding="utf-8",
            )
            args = argparse.Namespace(
                config=path,
                base_url=None,
                api_key=None,
                model=None,
                api=None,
                timeout=None,
                skip_model_list=False,
                prompt=[],
                check_only=False,
            )
            environment = {
                "OPENAI_BASE_URL": "http://env/v1",
                "OPENAI_API_KEY": "env-key",
                "AGENTS_MODEL": "env-model",
            }
            with patch.dict(os.environ, environment, clear=True):
                config = resolve_check_config(args)

        self.assertEqual(config.base_url, "http://env/v1")
        self.assertEqual(config.api_key, "env-key")
        self.assertEqual(config.model, "env-model")

    def test_invalid_url_is_rejected(self) -> None:
        args = argparse.Namespace(
            config=Path("missing.toml"),
            base_url="localhost:8000/v1",
            api_key="key",
            model="model",
            api="chat",
            timeout=5,
            skip_model_list=False,
            prompt=[],
            check_only=False,
        )
        with self.assertRaisesRegex(ValueError, "Invalid base URL"):
            resolve_check_config(args)


class ModelCheckTests(TestCase):
    def test_key_is_masked(self) -> None:
        self.assertEqual(_mask_api_key("sk-1234567890"), "sk-...7890")
        self.assertEqual(_mask_api_key("EMPTY"), "EMPTY")

    def test_successful_chat_request_returns_true(self) -> None:
        self.assertTrue(check_model(_config(), client_factory=_Client))

    def test_streaming_chat_collects_text(self) -> None:
        chunks = []
        for content in ("Hel", "lo"):
            delta = type("Delta", (), {"content": content})()
            choice = type("Choice", (), {"delta": delta})()
            chunks.append(type("Chunk", (), {"choices": [choice]})())

        completions = type("Completions", (), {})()
        completions.create = lambda **_kwargs: chunks
        client = type(
            "StreamingClient",
            (),
            {"chat": type("Chat", (), {"completions": completions})()},
        )()

        with patch("builtins.print"):
            result = _stream_chat_completion(
                client,
                _config(),
                [{"role": "user", "content": "Hi"}],
            )

        self.assertEqual(result, "Hello")
