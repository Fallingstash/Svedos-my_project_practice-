import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from utils import storage
from utils.storage import AudioStorageError, SupabaseAudioStorage
from storage3.exceptions import StorageApiError


class FakeBucket:
    def __init__(self):
        self.uploaded = None
        self.removed = []
        self.upload_error = None
        self.remove_error = None

    def upload(self, key, path, options):
        if self.upload_error:
            raise self.upload_error
        self.uploaded = (key, Path(path).read_bytes(), options)

    def remove(self, paths):
        if self.remove_error:
            raise self.remove_error
        self.removed.extend(paths)


class FakeStorageClient:
    def __init__(self):
        self.bucket = FakeBucket()
        self.storage = SimpleNamespace(from_=lambda _: self.bucket)


class SupabaseAudioStorageTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeStorageClient()
        secrets = {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASESERVICEROLE_KEY": "server-only-test-key",
        }
        self.secret_patch = patch.object(
            storage,
            "get_server_secret",
            side_effect=lambda name: secrets.get(name),
        )
        self.secret_patch.start()
        self.addCleanup(self.secret_patch.stop)

    def test_upload_uses_streamable_file_and_scoped_object_key(self):
        adapter = SupabaseAudioStorage(self.client)

        key = adapter.save_upload(
            "owner-1",
            "session-1",
            "track.wav",
            memoryview(b"audio bytes"),
            "audio/wav",
        )

        self.assertTrue(key.startswith("owner-1/session-1/"))
        self.assertEqual(self.client.bucket.uploaded[1], b"audio bytes")
        self.assertEqual(
            self.client.bucket.uploaded[2]["content-type"],
            "audio/wav",
        )
        self.assertEqual(self.client.bucket.uploaded[2]["upsert"], "false")

    def test_failed_upload_attempts_to_remove_a_partially_created_object(self):
        upload_error = StorageApiError(
            "provider response contains private request details",
            "MockStorageFailure",
            502,
        )
        self.client.bucket.upload_error = upload_error
        adapter = SupabaseAudioStorage(self.client)

        with self.assertLogs("utils.storage", level="ERROR") as captured:
            with self.assertRaises(AudioStorageError) as raised:
                adapter.save_upload(
                    "owner-1",
                    "session-1",
                    "track.wav",
                    memoryview(b"audio bytes"),
                    "audio/wav",
                )

        self.assertEqual(len(self.client.bucket.removed), 1)
        self.assertTrue(
            self.client.bucket.removed[0].startswith("owner-1/session-1/")
        )
        self.assertIs(raised.exception.__cause__, upload_error)
        self.assertIn("HTTP 502", str(raised.exception))
        self.assertIn("code=MockStorageFailure", str(raised.exception))
        self.assertIn("operation=upload", captured.output[0])
        self.assertIn("stage=storage_api_upload", captured.output[0])
        self.assertIn("error_type=StorageApiError", captured.output[0])
        self.assertIn(
            "supabase_error_code=MockStorageFailure",
            captured.output[0],
        )
        self.assertNotIn(
            "provider response contains private request details",
            captured.output[0],
        )
        self.assertNotIn("audio bytes", captured.output[0])

    def test_cleanup_failure_keeps_original_upload_diagnostic(self):
        upload_error = StorageApiError(
            "sensitive provider response body",
            "ServiceUnavailable",
            503,
        )
        self.client.bucket.upload_error = upload_error
        self.client.bucket.remove_error = RuntimeError(
            "sensitive cleanup response body"
        )
        adapter = SupabaseAudioStorage(self.client)

        with self.assertLogs("utils.storage", level="ERROR") as captured:
            with self.assertRaises(AudioStorageError) as raised:
                adapter.save_upload(
                    "owner-1",
                    "session-1",
                    "track.wav",
                    memoryview(b"audio bytes"),
                    "audio/wav",
                )

        self.assertIs(raised.exception.__cause__, upload_error)
        self.assertIn("HTTP 503", str(raised.exception))
        self.assertIn("code=ServiceUnavailable", str(raised.exception))
        self.assertIn("RuntimeError", str(raised.exception))
        self.assertEqual(len(captured.output), 2)
        self.assertIn("stage=storage_api_upload", captured.output[0])
        self.assertIn("stage=upload_rollback", captured.output[1])
        self.assertNotIn("sensitive provider response body", "\n".join(captured.output))
        self.assertNotIn("sensitive cleanup response body", "\n".join(captured.output))

    def test_download_streams_authenticated_bytes_to_owned_file(self):
        adapter = SupabaseAudioStorage(self.client)
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            iter_bytes=lambda size: iter((b"audio ", b"data")),
        )
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "restored.wav"
            with patch.object(storage.httpx, "stream", return_value=Context(response)) as stream:
                adapter.download_to_path(
                    "owner-1",
                    "session-1",
                    "owner-1/session-1/track.wav",
                    destination,
                )

            self.assertEqual(destination.read_bytes(), b"audio data")
            self.assertEqual(
                stream.call_args.kwargs["headers"]["Authorization"],
                "Bearer server-only-test-key",
            )

    def test_download_rejects_another_owners_key_before_network(self):
        adapter = SupabaseAudioStorage(self.client)
        with patch.object(storage.httpx, "stream") as stream:
            with self.assertRaises(PermissionError):
                adapter.download_to_path(
                    "owner-1",
                    "session-1",
                    "owner-2/session-1/track.wav",
                    Path("unused.wav"),
                )
        stream.assert_not_called()

    def test_failed_stream_removes_partial_file_and_reports_error(self):
        adapter = SupabaseAudioStorage(self.client)
        def fail_after_partial(*args, **kwargs):
            class BrokenResponse:
                def __enter__(self):
                    return self

                def __exit__(self, *exc_info):
                    return False

                def iter_bytes(self, size):
                    yield b"partial"
                    raise storage.httpx.ReadError("connection lost")

                def raise_for_status(self):
                    return None

            return BrokenResponse()

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "broken.wav"
            with patch.object(storage.httpx, "stream", new=fail_after_partial):
                with self.assertRaises(AudioStorageError):
                    adapter.download_to_path(
                        "owner-1",
                        "session-1",
                        "owner-1/session-1/track.wav",
                        destination,
                    )
            self.assertFalse(destination.exists())

    def test_public_audio_access_requires_a_current_matching_share_token(self):
        session = {
            "id": "session-1",
            "user_id": "owner-1",
            "track_path": "owner-1/session-1/track.wav",
            "file_metadata": [],
        }
        with patch(
            "utils.session_store.load_shared_session",
            side_effect=[session, None],
        ) as load_shared:
            authorized, owner_id = storage.authorize_session_audio(
                "session-1",
                "owner-1/session-1/track.wav",
                share_token="live-token",
            )
            self.assertEqual(authorized["id"], "session-1")
            self.assertEqual(owner_id, "owner-1")

            with self.assertRaises(PermissionError):
                storage.authorize_session_audio(
                    "session-1",
                    "owner-1/session-1/track.wav",
                    share_token="revoked-token",
                )
        self.assertEqual(load_shared.call_count, 2)

    def test_upload_metadata_includes_hash_and_processing_state(self):
        uploaded_file = SimpleNamespace(
            name="track.wav",
            type="audio/wav",
            getbuffer=lambda: memoryview(b"audio bytes"),
        )
        with patch.object(storage, "create_audio_storage") as create_adapter:
            create_adapter.return_value.save_upload.return_value = (
                "owner-1/session-1/track.wav"
            )
            object_key, metadata = storage.save_audio_upload(
                "owner-1",
                "session-1",
                uploaded_file,
                "track",
            )

        self.assertEqual(object_key, "owner-1/session-1/track.wav")
        self.assertEqual(
            metadata["sha256"],
            hashlib.sha256(b"audio bytes").hexdigest(),
        )
        self.assertEqual(metadata["processing_status"], "uploaded")

    def test_failed_storage_upload_does_not_create_file_metadata(self):
        uploaded_file = SimpleNamespace(
            name="track.wav",
            type="audio/wav",
            getbuffer=lambda: memoryview(b"audio bytes"),
        )
        with patch.object(storage, "create_audio_storage") as create_adapter:
            create_adapter.return_value.save_upload.side_effect = AudioStorageError(
                "Storage API rejected upload."
            )
            with self.assertRaises(AudioStorageError):
                storage.save_audio_upload(
                    "owner-1",
                    "session-1",
                    uploaded_file,
                    "track",
                )

        create_adapter.return_value.save_upload.assert_called_once()

    def test_backend_readiness_rejects_disabled_rls(self):
        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def execute(self, query, params=()):
                self.query = query

            def fetchall(self):
                return [
                    {"relname": name, "relrowsecurity": name != "sessions"}
                    for name in (
                        "sessions",
                        "session_files",
                        "message_feedback",
                        "request_rate_limits",
                        "ai_request_logs",
                    )
                ]

        class FakeStore:
            def __init__(self):
                self.connection = SimpleNamespace(cursor=FakeCursor)
                self.closed = False

            def close(self):
                self.closed = True

        fake_store = FakeStore()
        fake_supabase_module = ModuleType("utils.supabase_store")
        fake_supabase_module.get_supabase_store = lambda: fake_store
        with patch.object(
            storage,
            "get_storage_backend",
            return_value="supabase",
        ), patch.dict(
            sys.modules,
            {"utils.supabase_store": fake_supabase_module},
        ):
            with self.assertRaisesRegex(AudioStorageError, "Row Level Security"):
                storage.validate_backend_ready()

        self.assertTrue(fake_store.closed)


class Context:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self.response

    def __exit__(self, *exc_info):
        return False


if __name__ == "__main__":
    unittest.main()
