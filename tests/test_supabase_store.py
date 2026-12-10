import hashlib
import unittest
from contextlib import nullcontext
from datetime import datetime, timezone
from unittest.mock import patch

import psycopg

from utils.supabase_store import SupabaseStore, SupabaseStoreError


class FakeCursor:
    def __init__(self):
        self.statements = []
        self.rows = []
        self.fetchone_results = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def execute(self, query, params=()):
        self.statements.append((query, params))

    def fetchone(self):
        if self.fetchone_results:
            return self.fetchone_results.pop(0)
        return {"id": "session-1"}

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()

    def cursor(self):
        return self.fake_cursor

    def transaction(self):
        return nullcontext()


class SupabaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.connection = FakeConnection()
        self.store = SupabaseStore(self.connection)

    def test_session_upsert_has_matching_parameters_and_keeps_owner(self):
        session = {
            "id": "session-1",
            "user_id": "owner-1",
            "track_name": "track.wav",
            "display_name": "Mix",
            "genre": "Рэп",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "track_path": "owner-1/session-1/track.wav",
            "segments": [{"name": "Куплет", "start": 0, "end": 10}],
            "chat_history": [{"role": "user", "content": "question"}],
            "context_summary": "earlier choices",
            "context_summary_message_count": 1,
        }

        self.store.save_session(session, "owner-1")

        query, params = self.connection.fake_cursor.statements[1]
        self.assertEqual(query.count("%s"), len(params))
        self.assertIn("WHERE sessions.user_id = EXCLUDED.user_id", query)
        self.assertIn("context_summary_message_count", query)
        self.assertIn("last_message_at = EXCLUDED.last_message_at", query)
        values_clause = query.split(") VALUES (", 1)[1].split(")", 1)[0]
        self.assertEqual(values_clause.strip().rsplit(",", 1)[-1].strip(), "%s")
        self.assertEqual(params[19], "earlier choices")
        self.assertEqual(params[20], 1)

    def test_upsert_activity_changes_only_when_user_or_assistant_content_changes(self):
        self.connection.fake_cursor.fetchone_results = [
            {
                "chat_history_json": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "old answer"},
                ],
                "last_message_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
            },
            {"id": "session-1"},
        ]
        session = {
            "id": "session-1",
            "user_id": "owner-1",
            "track_name": "track.wav",
            "genre": "Рэп",
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
            "track_path": "owner-1/session-1/track.wav",
            "chat_history": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "old answer"},
                {"role": "assistant", "content": "new answer"},
            ],
        }
        now = datetime(2026, 1, 3, tzinfo=timezone.utc)

        with patch("utils.supabase_store.datetime") as mocked_datetime:
            mocked_datetime.now.return_value = now
            self.store.save_session(session, "owner-1")

        upsert_params = self.connection.fake_cursor.statements[1][1]
        self.assertEqual(
            upsert_params[7],
            "2026-01-03T00:00:00.000000Z",
        )

    def test_share_token_is_only_written_as_sha256_hash(self):
        with patch("utils.supabase_store.secrets.token_urlsafe", return_value="raw-share-token"):
            token = self.store.create_share_token("session-1", "owner-1")

        query, params = self.connection.fake_cursor.statements[0]
        self.assertEqual(token, "raw-share-token")
        self.assertIn("share_token_hash", query)
        self.assertIn(hashlib.sha256(token.encode("ascii")).hexdigest(), params)
        self.assertNotIn(token, params)

    def test_session_list_reports_share_state_without_token_material(self):
        now = datetime.now(timezone.utc)
        self.connection.fake_cursor.rows = [
            {
                "id": "session-1",
                "track_name": "mix.wav",
                "display_name": "Mix",
                "genre": "Рэп",
                "created_at": now,
                "updated_at": now,
                "last_message_at": now,
                "chat_history_json": [],
                "share_enabled": True,
            }
        ]

        sessions = self.store.list_sessions("owner-1")

        query, _params = self.connection.fake_cursor.statements[0]
        self.assertIn("share_enabled", query)
        self.assertIn(
            "ORDER BY last_message_at DESC, id DESC",
            query,
        )
        self.assertTrue(sessions[0]["share_enabled"])
        self.assertEqual(
            sessions[0]["last_message_at"],
            now.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        )
        self.assertNotIn("share_token", sessions[0])

    def test_analysis_marks_only_the_matching_source_file_as_analyzed(self):
        digest = "d" * 64
        self.connection.fake_cursor.fetchone = lambda: {
            "track_path": "owner-1/session-1/track.wav",
            "beat_path": None,
            "vocal_path": None,
        }

        self.store.save_analysis(
            "session-1",
            "owner-1",
            {"source_files": {"master": {"sha256": digest}}},
        )

        self.assertEqual(len(self.connection.fake_cursor.statements), 2)
        metadata_query, metadata_params = (
            self.connection.fake_cursor.statements[1]
        )
        self.assertIn("processing_status = 'analyzed'", metadata_query)
        self.assertEqual(
            metadata_params,
            (
                digest,
                "owner-1/session-1/track.wav",
                "session-1",
                "owner-1",
            ),
        )

    def test_database_query_errors_are_reported_as_storage_errors(self):
        def fail_query(*args, **kwargs):
            raise psycopg.OperationalError("connection lost")

        self.connection.fake_cursor.execute = fail_query

        with self.assertLogs("utils.supabase_store", level="ERROR") as captured:
            with self.assertRaisesRegex(
                SupabaseStoreError,
                "Supabase PostgreSQL",
            ):
                self.store.load_session("session-1", "owner-1")

        self.assertIn("event=supabaseoperationfailed", captured.output[0])
        self.assertIn("operation=load_session", captured.output[0])
        self.assertIn("session-1", captured.output[0])


if __name__ == "__main__":
    unittest.main()
