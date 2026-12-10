import unittest
from unittest.mock import Mock

from utils.attachment_profiles import (
    analyze_after_initial_session_persist,
    analyze_attachment_profiles,
)


class AttachmentProfileTests(unittest.TestCase):
    def test_new_session_is_persisted_before_profile_persistence(self):
        events = []

        session_ready = analyze_after_initial_session_persist(
            False,
            lambda: events.append("session") or True,
            lambda persist_result: events.append(
                ("profiles", persist_result)
            ),
        )

        self.assertTrue(session_ready)
        self.assertEqual(events, ["session", ("profiles", True)])

    def test_failed_initial_session_persistence_defers_profile_persistence(self):
        events = []

        session_ready = analyze_after_initial_session_persist(
            False,
            lambda: events.append("session") or False,
            lambda persist_result: events.append(
                ("profiles", persist_result)
            ),
        )

        self.assertFalse(session_ready)
        self.assertEqual(events, ["session", ("profiles", False)])

    def test_existing_session_does_not_save_a_second_parent_row(self):
        persist_session = Mock(return_value=False)
        analyze_profiles = Mock()

        self.assertTrue(
            analyze_after_initial_session_persist(
                True,
                persist_session,
                analyze_profiles,
            )
        )
        persist_session.assert_not_called()
        analyze_profiles.assert_called_once_with(persist_result=True)

    def test_master_and_reference_are_analyzed_independently_and_cached(self):
        sources = [
            {
                "file_id": "master-id",
                "filename": "mix.wav",
                "role": "track",
                "sha256": "a" * 64,
                "path": "master-path",
            },
            {
                "file_id": "reference-id",
                "filename": "mix.wav",
                "role": "reference",
                "sha256": "b" * 64,
                "path": "reference-path",
            },
        ]
        profiles = {}
        calls = []

        def analyze(source, segments):
            calls.append((source["file_id"], source["path"], segments))
            value = -8.0 if source["role"] == "track" else -12.0
            return {"loudness": value, "full_dsp": True}

        segments_for_role = lambda role: (
            [] if role == "reference" else [["Verse", 0.0, 5.0]]
        )
        self.assertTrue(
            analyze_attachment_profiles(
                sources,
                profiles,
                "v9",
                segments_for_role,
                analyze,
                lambda *_: None,
            )
        )

        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [(call[0], call[1]) for call in calls],
            [
                ("master-id", "master-path"),
                ("reference-id", "reference-path"),
            ],
        )
        master = profiles["master-id"]
        reference = profiles["reference-id"]
        self.assertEqual(master["result"]["loudness"], -8.0)
        self.assertEqual(reference["result"]["loudness"], -12.0)
        self.assertEqual(master["status"], "completed")
        self.assertEqual(reference["status"], "completed")
        self.assertEqual(master["algorithm_version"], "v9")
        self.assertEqual(reference["algorithm_version"], "v9")
        self.assertEqual(master["analysis_segments"], [["Verse", 0.0, 5.0]])
        self.assertEqual(reference["analysis_segments"], [])

        self.assertFalse(
            analyze_attachment_profiles(
                sources,
                profiles,
                "v9",
                segments_for_role,
                analyze,
                lambda *_: None,
            )
        )
        self.assertEqual(len(calls), 2)

    def test_restored_profile_is_reused_and_only_failed_file_retries_on_change(self):
        sources = [
            {
                "file_id": "master-id",
                "filename": "master.wav",
                "role": "track",
                "sha256": "a" * 64,
                "path": "master-path",
            },
            {
                "file_id": "reference-id",
                "filename": "reference.wav",
                "role": "reference",
                "sha256": "b" * 64,
                "path": "reference-path",
            },
        ]
        profiles = {
            "master-id": {
                "file_id": "master-id",
                "filename": "master.wav",
                "role": "track",
                "sha256": "a" * 64,
                "algorithm_version": "v9",
                "analysis_segments": [["Verse", 0.0, 5.0]],
                "status": "completed",
                "result": {"loudness": -8.0},
            }
        }
        calls = []

        def analyze(source, _):
            calls.append(source["file_id"])
            if source["file_id"] == "reference-id":
                raise ValueError("invalid reference")
            return {"loudness": -10.0}

        self.assertTrue(
            analyze_attachment_profiles(
                sources,
                profiles,
                "v9",
                lambda role: (
                    [] if role == "reference" else [["Verse", 0.0, 5.0]]
                ),
                analyze,
                lambda *_: None,
            )
        )
        self.assertEqual(calls, ["reference-id"])
        self.assertEqual(
            profiles["reference-id"]["status"],
            "failed",
        )
        self.assertEqual(
            profiles["reference-id"]["error"],
            "invalid reference",
        )

        sources[1]["sha256"] = "c" * 64
        self.assertTrue(
            analyze_attachment_profiles(
                sources,
                profiles,
                "v9",
                lambda role: (
                    [] if role == "reference" else [["Verse", 0.0, 5.0]]
                ),
                lambda source, _: (
                    calls.append(source["file_id"])
                    or {"loudness": -12.0}
                ),
                lambda *_: None,
            )
        )
        self.assertEqual(calls, ["reference-id", "reference-id"])
        self.assertEqual(
            profiles["reference-id"]["status"],
            "completed",
        )
        self.assertEqual(profiles["reference-id"]["sha256"], "c" * 64)


if __name__ == "__main__":
    unittest.main()
