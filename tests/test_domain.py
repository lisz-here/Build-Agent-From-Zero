import argparse
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import TestCase

from agents.main import (
    _domain_argument,
    _resolve_domain_argument,
    _split_command,
    _suspected_command,
)
from agents.memory import ShortTermMemory, format_deletion, normalize_domain
from agents.tools import SessionContext, create_memory_tools


class FormatDeletionTests(TestCase):
    def test_named_domain(self) -> None:
        self.assertEqual(
            format_deletion(6, "general"),
            "Deleted 6 short-term memories from 'general'.",
        )

    def test_all_domains(self) -> None:
        self.assertEqual(
            format_deletion(6, None),
            "Deleted 6 short-term memories from all domains.",
        )

    def test_singular_and_zero(self) -> None:
        self.assertEqual(
            format_deletion(1, "work"),
            "Deleted 1 short-term memory from 'work'.",
        )
        self.assertEqual(
            format_deletion(0, "work"),
            "Deleted 0 short-term memories from 'work'.",
        )


class NormalizeDomainTests(TestCase):
    def test_case_and_whitespace_collapse(self) -> None:
        self.assertEqual(normalize_domain("Work"), "work")
        self.assertEqual(normalize_domain("  work  "), "work")
        self.assertEqual(normalize_domain("Oil   Price"), "oil price")
        self.assertEqual(normalize_domain("油价\t分析"), "油价 分析")
        self.assertEqual(normalize_domain("   "), "")


class SplitCommandTests(TestCase):
    def test_command_word_is_casefolded_and_argument_kept_raw(self) -> None:
        self.assertEqual(_split_command("/DOMAIN Work"), ("/domain", "Work"))
        self.assertEqual(_split_command("  /domain   coding  "), ("/domain", "coding"))

    def test_tab_and_full_width_space_are_separators(self) -> None:
        self.assertEqual(_split_command("/domain\twork"), ("/domain", "work"))
        self.assertEqual(_split_command("/domain　work"), ("/domain", "work"))

    def test_missing_argument(self) -> None:
        self.assertEqual(_split_command("/domain"), ("/domain", ""))
        self.assertEqual(_split_command("   "), ("", ""))


class DomainArgumentTests(TestCase):
    def test_valid_domain_is_normalized(self) -> None:
        self.assertEqual(_domain_argument("Work"), "work")
        self.assertEqual(_domain_argument("  Oil   Price "), "oil price")

    def test_empty_domain_is_rejected(self) -> None:
        domain, error = _resolve_domain_argument("")
        self.assertIsNone(domain)
        self.assertIn("empty", error)

    def test_overlong_domain_is_rejected_not_truncated(self) -> None:
        domain, error = _resolve_domain_argument("a" * 81)
        self.assertIsNone(domain)
        self.assertIn("too long", error)
        self.assertIn("81", error)

    def test_boundary_length_is_accepted(self) -> None:
        domain, error = _resolve_domain_argument("a" * 80)
        self.assertEqual(domain, "a" * 80)
        self.assertEqual(error, "")

    def test_argparse_type_rejects_bad_domains(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            _domain_argument("a" * 81)
        with self.assertRaises(argparse.ArgumentTypeError):
            _domain_argument("   ")


class CommandDetectionTests(TestCase):
    def test_known_commands_are_commands(self) -> None:
        self.assertEqual(_suspected_command("/domain"), "/domain")
        self.assertEqual(_suspected_command("/memoriesx"), "/memories")

    def test_domains_is_its_own_command_not_a_domain_typo(self) -> None:
        # /domains used to be reported as a misspelling of /domain, which made
        # a legitimate command look like a typo.
        self.assertEqual(_suspected_command("/domains"), "/domains")
        self.assertEqual(_suspected_command("/domains "), "/domains")
        self.assertEqual(_suspected_command("/memories"), "/memories")

    def test_path_question_is_not_a_command(self) -> None:
        self.assertIsNone(_suspected_command("/workspace/src/agents/main.py"))
        self.assertIsNone(_suspected_command("/workspace/"))
        self.assertIsNone(_suspected_command("/tmp"))

    def test_typo_is_treated_as_command(self) -> None:
        self.assertEqual(_suspected_command("/domaincode"), "/domain")
        self.assertEqual(_suspected_command("/domai"), "/domain")
        self.assertEqual(_suspected_command("/exitx"), "/exit")

    def test_domain_is_not_reported_as_a_typo_of_domains(self) -> None:
        # /domain is a prefix of /domains; prefix matching must not invert it.
        self.assertEqual(_suspected_command("/domain"), "/domain")
        self.assertEqual(_suspected_command("/quit"), "/quit")

    def test_short_prefixes_are_not_typos(self) -> None:
        # Short prefixes would swallow ordinary slash-prefixed prompts.
        self.assertIsNone(_suspected_command("/do"))
        self.assertIsNone(_suspected_command("/cl"))
        self.assertIsNone(_suspected_command("/etc/hosts"))
        self.assertIsNone(_suspected_command("/usr/local/bin"))


class DomainMemoryTests(TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.memory = ShortTermMemory(Path(self._dir.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_partitions_are_case_insensitive(self) -> None:
        self.memory.remember("local", "Work", "deploy on fridays")
        items = self.memory.recall("local", domain="work")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].domain, "work")

    def test_legacy_mixed_case_rows_are_migrated_on_startup(self) -> None:
        path = Path(self._dir.name) / "legacy.sqlite3"
        legacy = ShortTermMemory(path)
        legacy.remember("local", "work", "deploy on fridays")
        # Simulate a row written before normalization existed.
        with legacy._lock, legacy._connect() as connection:
            connection.execute("UPDATE short_term_memory SET domain = 'Work'")

        reopened = ShortTermMemory(path)
        items = reopened.recall("local", domain="work")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].domain, "work")

    def test_forget_targets_the_named_domain(self) -> None:
        self.memory.remember("local", "work", "a")
        self.memory.remember("local", "news", "b")
        deleted = self.memory.forget("local", "NEWS")
        self.assertEqual(deleted, 1)
        self.assertEqual(len(self.memory.recall("local", domain="work")), 1)
        self.assertEqual(self.memory.recall("local", domain="news"), [])

    def test_tie_prefers_newer_fragment(self) -> None:
        older = self.memory.remember("local", "general", "python 3.12")
        newer = self.memory.remember("local", "general", "python 3.12")
        # Force a distinct creation time without sleeping.
        with self.memory._lock, self.memory._connect() as connection:
            connection.execute(
                "UPDATE short_term_memory SET created_at = ? WHERE id = ?",
                (
                    (older.created_at - timedelta(hours=1)).isoformat(),
                    older.id,
                ),
            )
        items = self.memory.recall("local", "python", preferred_domain="general")
        self.assertEqual([item.id for item in items], [newer.id, older.id])

    def test_recall_without_preferred_domain_still_ranks(self) -> None:
        self.memory.remember("local", "coding", "the project uses python 3.12")
        items = self.memory.recall("local", "python")
        self.assertEqual(len(items), 1)

    def test_domains_lists_only_partitions_with_unexpired_rows(self) -> None:
        self.memory.remember("local", "work", "a")
        self.memory.remember("local", "work", "b")
        self.memory.remember("local", "news", "c")
        self.memory.remember("other", "coding", "d")

        self.assertEqual(self.memory.domains("local"), [("news", 1), ("work", 2)])
        self.assertEqual(self.memory.domains("nobody"), [])

    def test_cross_domain_false_scopes_recall(self) -> None:
        scoped = ShortTermMemory(
            Path(self._dir.name) / "scoped.sqlite3", cross_domain=False
        )
        scoped.remember("local", "work", "budget review")
        scoped.remember("local", "news", "budget review")
        items = scoped.recall("local", "budget", preferred_domain="work")
        self.assertEqual([item.domain for item in items], ["work"])


class MemoryToolDomainTests(TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.memory = ShortTermMemory(Path(self._dir.name) / "memory.sqlite3")
        self.context = SessionContext(user_id="local", domain="general")
        self.remember, self.recall, self.forget = create_memory_tools(
            self.memory, self.context
        )

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_remember_defaults_to_current_domain(self) -> None:
        self.remember.invoke({"content": "prefers short answers"})
        self.assertEqual(len(self.memory.recall("local", domain="general")), 1)

    def test_forget_reports_the_domain_it_actually_cleared(self) -> None:
        self.memory.remember("local", "news", "headline")
        self.memory.remember("local", "general", "current")

        message = self.forget.invoke({"domain": "news"})

        self.assertIn("'news'", message)
        self.assertIn("Deleted 1", message)
        self.assertEqual(len(self.memory.recall("local", domain="general")), 1)

    def test_forget_all_clears_everything(self) -> None:
        self.memory.remember("local", "news", "headline")
        self.memory.remember("local", "general", "current")
        message = self.forget.invoke({"domain": "all"})
        self.assertIn("all domains", message)
        self.assertEqual(self.memory.forget("local"), 0)

    def test_recall_tool_uses_current_domain_as_preference(self) -> None:
        self.memory.remember("local", "general", "python 3.12")
        self.memory.remember("local", "news", "python 3.12")
        text = self.recall.invoke({"query": "python"})
        self.assertTrue(text.startswith("- [general]"))
