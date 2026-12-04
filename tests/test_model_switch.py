import os
from unittest import TestCase
from unittest.mock import patch

from agents.main import _model_override, _resolve_model_id

CONFIG = {"model": "deepseek-v4-flash"}


class ResolveModelIdTests(TestCase):
    """[llm].model is the default; an explicit override always wins."""

    def test_config_value_used_without_override(self) -> None:
        self.assertEqual(_resolve_model_id(CONFIG), "deepseek-v4-flash")

    def test_override_wins_over_config(self) -> None:
        self.assertEqual(
            _resolve_model_id(CONFIG, "deepseek-v4-pro"), "deepseek-v4-pro"
        )

    def test_override_is_stripped(self) -> None:
        self.assertEqual(
            _resolve_model_id(CONFIG, "  deepseek-v4-pro  "), "deepseek-v4-pro"
        )

    def test_blank_override_falls_back_to_config(self) -> None:
        for blank in ("", "   ", "\t"):
            with self.subTest(blank=repr(blank)):
                self.assertEqual(_resolve_model_id(CONFIG, blank), "deepseek-v4-flash")

    def test_override_allows_missing_config_model(self) -> None:
        self.assertEqual(_resolve_model_id({}, "deepseek-v4-pro"), "deepseek-v4-pro")

    def test_missing_config_model_still_fails_without_override(self) -> None:
        with self.assertRaises(ValueError):
            _resolve_model_id({})
        with self.assertRaises(ValueError):
            _resolve_model_id({"model": "   "})


class ModelOverridePrecedenceTests(TestCase):
    """CLI flag > AGENTS_MODEL env var > unset."""

    def test_cli_wins_over_env(self) -> None:
        with patch.dict(os.environ, {"AGENTS_MODEL": "from-env"}):
            self.assertEqual(_model_override("from-cli"), "from-cli")

    def test_env_used_when_cli_absent(self) -> None:
        with patch.dict(os.environ, {"AGENTS_MODEL": "from-env"}):
            self.assertEqual(_model_override(None), "from-env")

    def test_env_value_is_stripped(self) -> None:
        with patch.dict(os.environ, {"AGENTS_MODEL": "  deepseek-v4-pro \n"}):
            self.assertEqual(_model_override(None), "deepseek-v4-pro")

    def test_blank_sources_resolve_to_none(self) -> None:
        with patch.dict(os.environ, {"AGENTS_MODEL": "   "}):
            self.assertIsNone(_model_override(None))
        with patch.dict(os.environ, {"AGENTS_MODEL": "from-env"}):
            self.assertIsNone(_model_override("   "))

    def test_unset_resolves_to_none(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_model_override(None))

    def test_env_override_end_to_end(self) -> None:
        with patch.dict(os.environ, {"AGENTS_MODEL": "deepseek-v4-pro"}):
            self.assertEqual(
                _resolve_model_id(CONFIG, _model_override(None)), "deepseek-v4-pro"
            )
