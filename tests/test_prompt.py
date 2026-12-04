from unittest import TestCase
from unittest.mock import Mock, patch

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from agents.main import (
    COMMAND_NAMES,
    COMMANDS,
    CommandCompleter,
    _command_summary,
    _create_prompt_session,
    _read_user_input,
)


def _complete(text: str, domains: tuple[str, ...] = ()) -> list:
    completer = CommandCompleter(domains=lambda: domains)
    return list(completer.get_completions(Document(text), CompleteEvent()))


class PromptInputTests(TestCase):
    @patch("agents.main.sys.stdout.isatty", return_value=False)
    @patch("agents.main.sys.stdin.isatty", return_value=False)
    def test_non_tty_uses_standard_input(self, _stdin: Mock, _stdout: Mock) -> None:
        self.assertIsNone(_create_prompt_session())

        with patch("builtins.input", return_value="hello") as input_mock:
            self.assertEqual(_read_user_input(None), "hello")
            input_mock.assert_called_once_with("User: ")

    def test_tty_session_is_used_for_prompt(self) -> None:
        session = Mock()
        session.prompt.return_value = "edited input"

        self.assertEqual(_read_user_input(session), "edited input")
        session.prompt.assert_called_once_with("User: ")

    @patch("agents.main.sys.stdout.isatty", return_value=True)
    @patch("agents.main.sys.stdin.isatty", return_value=True)
    def test_tty_session_wires_the_completer(self, _stdin: Mock, _stdout: Mock) -> None:
        session = _create_prompt_session(CommandCompleter())
        self.assertIsNotNone(session)
        self.assertIsNotNone(session.completer)
        self.assertTrue(session.complete_while_typing)
        # prompt_toolkit disables complete_while_typing while history search
        # is on, so the completer must win that trade-off.
        self.assertFalse(session.enable_history_search)

        # Without a completer the session stays completion-free (and plain for pipes).
        plain = _create_prompt_session()
        self.assertIsNotNone(plain)
        self.assertIsNone(plain.completer)


class CommandCompleterTests(TestCase):
    def test_plain_question_has_no_completions(self) -> None:
        self.assertEqual(_complete("你好，介绍一下这个项目"), [])

    def test_slash_lists_every_registered_command(self) -> None:
        texts = [completion.text for completion in _complete("/")]
        self.assertEqual(texts, list(COMMAND_NAMES))
        self.assertTrue(
            all(completion.display_meta_text for completion in _complete("/"))
        )

    def test_prefix_filters_commands(self) -> None:
        self.assertEqual(
            [completion.text for completion in _complete("/me")], ["/memories"]
        )

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(
            [completion.text for completion in _complete("/Me")], ["/memories"]
        )

    def test_arguments_include_keywords_and_known_domains(self) -> None:
        results = _complete("/memories ", domains=("coding", "general"))
        self.assertEqual(
            [completion.text for completion in results],
            ["current", "all", "coding", "general"],
        )

    def test_argument_prefix_filters(self) -> None:
        results = _complete("/forget c", domains=("coding", "general"))
        self.assertEqual(
            [completion.text for completion in results], ["current", "coding"]
        )

    def test_domain_command_offers_known_domains(self) -> None:
        results = _complete("/domain c", domains=("coding", "general"))
        self.assertEqual([completion.text for completion in results], ["coding"])
        # Replaces only the partially typed word.
        self.assertEqual(results[0].start_position, -1)

    def test_no_argument_command_stays_quiet_after_a_space(self) -> None:
        self.assertEqual(_complete("/clear ", domains=("coding",)), [])
        self.assertEqual(_complete("/domains ", domains=("coding",)), [])

    def test_second_word_ends_completion(self) -> None:
        self.assertEqual(_complete("/memories current extra"), [])

    def test_trailing_space_after_full_argument_stays_quiet(self) -> None:
        self.assertEqual(_complete("/memories current "), [])

    def test_unknown_slash_line_gets_no_arguments(self) -> None:
        self.assertEqual(_complete("/workspace/src/app.py "), [])


class CommandRegistryTests(TestCase):
    def test_help_is_registered_for_typo_detection(self) -> None:
        self.assertIn("/help", COMMAND_NAMES)

    def test_names_and_summary_derive_from_registry(self) -> None:
        self.assertEqual(
            COMMAND_NAMES,
            tuple(name for spec in COMMANDS for name in spec.names),
        )
        summary = _command_summary()
        self.assertTrue(summary.startswith("Commands: "))
        for spec in COMMANDS:
            self.assertIn(spec.usage, summary)

    def test_every_command_documents_itself(self) -> None:
        for spec in COMMANDS:
            with self.subTest(command=spec.names[0]):
                self.assertTrue(spec.usage)
                self.assertTrue(spec.help)
