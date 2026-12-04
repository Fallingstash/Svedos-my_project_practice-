import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import backup_supabase
from scripts.backup_supabase import _postgres_environment, _safe_audio_path


class SupabaseBackupTests(unittest.TestCase):
    def test_postgres_uri_credentials_are_decoded_into_child_environment(self):
        environment = _postgres_environment(
            "postgresql://db%40user:p%3Aword@db.example.com:6543/postgres"
            "?sslmode=verify-full"
        )

        self.assertEqual(environment["PGUSER"], "db@user")
        self.assertEqual(environment["PGPASSWORD"], "p:word")
        self.assertEqual(environment["PGHOST"], "db.example.com")
        self.assertEqual(environment["PGPORT"], "6543")
        self.assertEqual(environment["PGSSLMODE"], "verify-full")

    def test_storage_export_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_root = Path(directory) / "audio"
            audio_root.mkdir()

            with self.assertRaises(RuntimeError):
                _safe_audio_path(audio_root, "../outside.wav")

            self.assertEqual(
                _safe_audio_path(audio_root, "owner/session/track.wav"),
                audio_root / "owner" / "session" / "track.wav",
            )

    def test_database_dump_keeps_credentials_out_of_command_arguments(self):
        secret = "db-password-do-not-log"
        command_arguments = {}

        def fake_run(command, **kwargs):
            command_arguments["command"] = command
            command_arguments["environment"] = kwargs["env"]
            dump_path = Path(command[command.index("--file") + 1])
            dump_path.write_bytes(b"database dump")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "database.dump"
            with patch.object(
                backup_supabase.shutil,
                "which",
                return_value="pg_dump",
            ), patch.object(
                backup_supabase.subprocess,
                "run",
                side_effect=fake_run,
            ):
                backup_supabase._dump_database(
                    f"postgresql://dbuser:{secret}@db.example.com/postgres",
                    destination,
                )

        self.assertNotIn(secret, command_arguments["command"])
        self.assertEqual(
            command_arguments["environment"]["PGPASSWORD"],
            secret,
        )
        self.assertIn("--schema=public", command_arguments["command"])


if __name__ == "__main__":
    unittest.main()
