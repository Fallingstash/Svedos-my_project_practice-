import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from utils import session_store


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "sessions.db"
        self.database_patch = patch.object(
            session_store,
            "DATABASE_PATH",
            self.database_path,
        )
        self.database_patch.start()
        self.addCleanup(self.database_patch.stop)
        self.environment_patch = patch.dict(
            os.environ,
            {
                "SVEDOS_ENV": "development",
                "SVEDOSSTORAGEBACKEND": "local",
            },
        )
        self.environment_patch.start()
        self.addCleanup(self.environment_patch.stop)
        self.addCleanup(self.temporary_directory.cleanup)

    @staticmethod
    def make_session(session_id="session-1", user_id="owner-1"):
        return {
            "id": session_id,
            "user_id": user_id,
            "track_name": "track.wav",
            "display_name": "track.wav",
            "genre": "Рэп",
            "created_at": "2026-01-01T00:00:00+00:00",
            "track_path": "history/session-1/track.wav",
            "segments": [{"name": "Куплет", "start": 0, "end": 10}],
            "chat_history": [
                {"role": "user", "content": "Как звучит трек?"},
                {"role": "assistant", "content": "Проверь баланс."},
            ],
            "old_spectrum": [-12.0, -6.0],
            "old_frequencies": [0.0, 3.9],
            "context_summary": "Saved user decisions.",
            "context_summary_message_count": 1,
        }

    def test_create_load_list_and_delete_are_owner_scoped(self):
        session_store.save_session(self.make_session(), "owner-1")

        loaded = session_store.load_session("session-1", "owner-1")
        self.assertEqual(loaded["segments"][0]["name"], "Куплет")
        self.assertEqual(len(loaded["chat_history"]), 2)
        self.assertEqual(loaded["old_spectrum"], [-12.0, -6.0])
        self.assertEqual(loaded["old_frequencies"], [0.0, 3.9])
        self.assertEqual(loaded["context_summary"], "Saved user decisions.")
        self.assertEqual(loaded["context_summary_message_count"], 1)
        self.assertIsNone(session_store.load_session("session-1", "other-user"))
        self.assertEqual(
            [item["id"] for item in session_store.list_sessions("owner-1")],
            ["session-1"],
        )
        self.assertEqual(session_store.list_sessions("other-user"), [])

        with self.assertRaises(ValueError):
            session_store.delete_session("session-1", "other-user")
        self.assertIsNotNone(session_store.load_session("session-1", "owner-1"))

        session_store.delete_session("session-1", "owner-1")
        self.assertIsNone(session_store.load_session("session-1", "owner-1"))

    def test_analysis_updates_file_hash_and_processing_status(self):
        audio_path = (
            Path(self.temporary_directory.name)
            / "history"
            / "session-1"
            / "track.wav"
        )
        session = self.make_session()
        session["track_path"] = str(audio_path)
        session["file_metadata"] = [
            {
                "object_key": str(audio_path),
                "role": "track",
                "original_name": "track.wav",
                "byte_size": 5,
                "sha256": "a" * 64,
                "processing_status": "uploaded",
            }
        ]
        with patch.object(
            session_store,
            "DATA_DIRECTORY",
            Path(self.temporary_directory.name),
        ):
            session_store.save_session(session, "owner-1")
            analysis_data = {
                "source_files": {
                    "master": {
                        "name": "track.wav",
                        "sha256": "b" * 64,
                    }
                }
            }
            session_store.save_analysis(
                "session-1",
                "owner-1",
                analysis_data,
            )
            session["analysis_data"] = analysis_data
            session_store.save_session(session, "owner-1")

        loaded = session_store.load_session("session-1", "owner-1")
        self.assertEqual(loaded["analysis_data"]["source_files"]["master"]["sha256"], "b" * 64)
        self.assertEqual(loaded["file_metadata"][0]["sha256"], "b" * 64)
        self.assertEqual(
            loaded["file_metadata"][0]["processing_status"],
            "analyzed",
        )

    def test_analysis_update_requires_initial_session_row_to_be_saved_first(self):
        analysis_data = {"attachment_profiles": {"file-1": {"status": "completed"}}}

        with self.assertRaisesRegex(ValueError, "Сессия не найдена"):
            session_store.save_analysis(
                "first-upload-session",
                "owner-1",
                analysis_data,
            )

        session_store.save_session(
            self.make_session("first-upload-session"),
            "owner-1",
        )
        session_store.save_analysis(
            "first-upload-session",
            "owner-1",
            analysis_data,
        )

        loaded = session_store.load_session(
            "first-upload-session",
            "owner-1",
        )
        self.assertEqual(loaded["analysis_data"], analysis_data)

    def test_session_list_supports_owner_scoped_pages(self):
        for session_id in ("session-1", "session-2", "session-3"):
            session_store.save_session(self.make_session(session_id), "owner-1")
        connection = session_store._connect()
        try:
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                ("2026-01-03T00:00:00+00:00", "session-3"),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                ("2026-01-02T00:00:00+00:00", "session-2"),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                ("2026-01-01T00:00:00+00:00", "session-1"),
            )
            connection.commit()
        finally:
            connection.close()

        self.assertEqual(
            [
                session["id"]
                for session in session_store.list_sessions(
                    "owner-1",
                    limit=2,
                    offset=0,
                )
            ],
            ["session-3", "session-2"],
        )
        self.assertEqual(
            [
                session["id"]
                for session in session_store.list_sessions(
                    "owner-1",
                    limit=2,
                    offset=2,
                )
            ],
            ["session-1"],
        )
        self.assertEqual(
            session_store.list_sessions("other-user", limit=2, offset=0),
            [],
        )
        with self.assertRaises(ValueError):
            session_store.list_sessions("owner-1", limit=0)

    def test_session_list_reports_share_state_without_exposing_token(self):
        session_store.save_session(self.make_session(), "owner-1")
        self.assertFalse(
            session_store.list_sessions("owner-1")[0]["share_enabled"]
        )

        token = session_store.create_share_token("session-1", "owner-1")
        session = session_store.list_sessions("owner-1")[0]

        self.assertTrue(session["share_enabled"])
        self.assertNotIn(token, repr(session))

    def test_upsert_cannot_transfer_session_to_another_owner(self):
        session_store.save_session(self.make_session(), "owner-1")
        attempted_transfer = self.make_session(user_id="other-user")
        attempted_transfer["track_name"] = "attacker.wav"

        with self.assertRaises(PermissionError):
            session_store.save_session(attempted_transfer, "other-user")

        loaded = session_store.load_session("session-1", "owner-1")
        self.assertEqual(loaded["track_name"], "track.wav")
        self.assertIsNone(
            session_store.load_session("session-1", "other-user")
        )

    def test_repeated_save_updates_session_without_changing_its_owner(self):
        session_store.save_session(self.make_session(), "owner-1")
        session_store.rename_session("session-1", "owner-1", "Custom")
        updated = self.make_session()
        updated["chat_history"].append(
            {"role": "user", "content": "И еще вопрос."}
        )
        updated["display_name"] = "Renamed"
        session_store.save_session(updated, "owner-1")

        loaded = session_store.load_session("session-1", "owner-1")
        self.assertEqual(loaded["display_name"], "Custom")
        self.assertEqual(len(loaded["chat_history"]), 3)

    def test_existing_database_migrates_without_losing_session_history(self):
        connection = sqlite3.connect(self.database_path)
        connection.execute(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                track_name TEXT NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                genre TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                track_path TEXT NOT NULL,
                reference_path TEXT,
                analysis_mode TEXT NOT NULL DEFAULT 'master',
                beat_path TEXT,
                vocal_path TEXT,
                segments_json TEXT NOT NULL,
                chat_history_json TEXT NOT NULL,
                vibe_description TEXT NOT NULL DEFAULT ''
            )
            """
        )
        connection.execute(
            """
            INSERT INTO sessions (
                id, user_id, track_name, display_name, genre, created_at,
                updated_at, track_path, reference_path, analysis_mode, beat_path,
                vocal_path, segments_json, chat_history_json, vibe_description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-session",
                "owner-1",
                "old.wav",
                "old.wav",
                "Рэп",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                "history/legacy-session/old.wav",
                None,
                "master",
                None,
                None,
                "[]",
                '[{"role":"user","content":"saved"}]',
                "",
            ),
        )
        connection.commit()
        connection.close()

        loaded = session_store.load_session("legacy-session", "owner-1")

        self.assertEqual(loaded["chat_history"][0]["content"], "saved")
        self.assertIsNone(loaded["old_spectrum"])
        self.assertIsNone(loaded["old_frequencies"])

    def test_existing_file_metadata_is_migrated_to_session_files(self):
        connection = sqlite3.connect(self.database_path)
        connection.execute(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                track_name TEXT NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                genre TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                track_path TEXT NOT NULL,
                reference_path TEXT,
                analysis_mode TEXT NOT NULL DEFAULT 'master',
                beat_path TEXT,
                vocal_path TEXT,
                segments_json TEXT NOT NULL,
                chat_history_json TEXT NOT NULL,
                vibe_description TEXT NOT NULL DEFAULT '',
                file_metadata_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO sessions (
                id, user_id, track_name, genre, created_at, updated_at,
                track_path, segments_json, chat_history_json, file_metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-files",
                "owner-1",
                "old.wav",
                "Рэп",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                "history/legacy-files/old.wav",
                "[]",
                "[]",
                '[{"object_key":"/data/history/legacy-files/old.wav",'
                '"role":"track","original_name":"old.wav","byte_size":5}]',
            ),
        )
        connection.commit()
        connection.close()

        loaded = session_store.load_session("legacy-files", "owner-1")

        self.assertEqual(len(loaded["file_metadata"]), 1)
        self.assertEqual(
            loaded["file_metadata"][0]["object_key"],
            "/data/history/legacy-files/old.wav",
        )

    def test_existing_session_files_schema_gains_integrity_columns(self):
        connection = sqlite3.connect(self.database_path)
        connection.execute(
            """
            CREATE TABLE session_files (
                object_key TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                role TEXT NOT NULL,
                original_name TEXT NOT NULL,
                content_type TEXT,
                byte_size INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO session_files (
                object_key, session_id, owner_id, role, original_name,
                byte_size, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "history/old-session/track.wav",
                "old-session",
                "owner-1",
                "track",
                "track.wav",
                12,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()

        migrated = session_store._connect()
        try:
            columns = {
                row["name"]
                for row in migrated.execute("PRAGMA table_info(session_files)")
            }
            file_row = migrated.execute(
                "SELECT * FROM session_files WHERE session_id = ?",
                ("old-session",),
            ).fetchone()
        finally:
            migrated.close()

        self.assertIn("sha256", columns)
        self.assertIn("processing_status", columns)
        self.assertEqual(file_row["object_key"], "history/old-session/track.wav")
        self.assertIsNone(file_row["sha256"])
        self.assertEqual(file_row["processing_status"], "unknown")

    def test_rename_and_message_rate_limit_are_scoped(self):
        session_store.save_session(self.make_session(), "owner-1")
        with self.assertRaises(ValueError):
            session_store.rename_session("session-1", "other-user", "Changed")

        session_store.rename_session("session-1", "owner-1", "Mix v2")
        self.assertEqual(
            session_store.load_session("session-1", "owner-1")["display_name"],
            "Mix v2",
        )
        self.assertTrue(session_store.allow_ai_request("owner-1"))
        self.assertFalse(session_store.allow_ai_request("owner-1"))
        self.assertTrue(session_store.allow_ai_request("other-user"))

    def test_concurrent_requests_apply_the_rate_limit_once(self):
        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(
                executor.map(
                    lambda _: session_store.allow_ai_request("parallel-user"),
                    range(6),
                )
            )

        self.assertEqual(sum(results), 1)

    def test_old_recovery_api_is_disabled_and_share_is_explicit(self):
        session_store.save_session(self.make_session("session-1", "owner-1"), "owner-1")
        session_store.save_session(self.make_session("session-2", "owner-1"), "owner-1")

        with self.assertRaises(RuntimeError):
            session_store.create_recovery_token("session-1", "owner-1")
        self.assertIsNone(
            session_store.load_session_for_recovery_token("old-token")
        )

        token = session_store.create_share_token("session-1", "owner-1")
        loaded = session_store.load_shared_session(token)
        self.assertEqual(loaded["id"], "session-1")
        self.assertIsNone(session_store.load_shared_session("wrong-token"))
        self.assertIsNone(session_store.load_shared_session("non-ascii-ключ"))

        updated = self.make_session("session-1", "attacker")
        updated["chat_history"] = [{"role":"assistant","content":"updated"}]
        with self.assertRaises(RuntimeError):
            session_store.save_session_for_recovery_token(token, updated)
        session_store.revoke_share_token("session-1", "owner-1")
        self.assertIsNone(session_store.load_shared_session(token))
        self.assertIsNotNone(session_store.load_session("session-2", "owner-1"))

    def test_delete_session_removes_only_owned_files_inside_data_directory(self):
        with tempfile.TemporaryDirectory() as data_directory:
            data_root = Path(data_directory)
            with patch.object(session_store, "DATA_DIRECTORY", data_root):
                session_dir = data_root / "history" / "session-delete"
                session_dir.mkdir(parents=True)
                track = session_dir / "track.wav"
                track.write_bytes(b"audio")
                session_store.save_session({
                    **self.make_session("session-delete", "owner-1"),
                    "track_path": str(track),
                }, "owner-1")

                session_store.delete_session("session-delete", "owner-1")

                self.assertFalse(track.exists())
                self.assertIsNone(
                    session_store.load_session("session-delete", "owner-1")
                )


if __name__ == "__main__":
    unittest.main()
