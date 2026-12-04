from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from deepagents.backends import CompositeBackend

from agents.main import _build_backend


class FilesystemBackendTests(TestCase):
    def test_workspace_route_reads_real_project_files(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("workspace file", encoding="utf-8")
            config_path = root / "config.toml"
            config_path.write_text("", encoding="utf-8")

            backend = _build_backend(
                {"filesystem": {"workspace_root": "."}}, config_path
            )

            self.assertIsInstance(backend, CompositeBackend)
            listing = backend.ls("/workspace/")
            read_result = backend.read("/workspace/README.md")

            self.assertFalse(listing.error)
            self.assertEqual(
                {item["path"] for item in listing.entries},
                {"/workspace/README.md", "/workspace/config.toml"},
            )
            self.assertEqual(read_result.file_data["content"], "workspace file")

    def test_missing_workspace_root_fails_early(self) -> None:
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            with self.assertRaises(ValueError):
                _build_backend(
                    {"filesystem": {"workspace_root": "missing"}}, config_path
                )
