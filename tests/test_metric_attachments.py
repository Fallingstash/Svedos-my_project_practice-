import unittest

from utils.dsp_context import (
    build_active_attachment_context,
    build_structured_analysis_metrics,
)
from utils.metric_attachments import build_metric_attachment_snapshot
from utils.pending_ai import (
    REQUEST_MARKER,
    begin_pending_ai_request,
    complete_pending_ai_request,
    fail_pending_ai_request,
    queue_chat_request,
    restore_pending_ai_request,
    retry_pending_ai_request,
)
from utils.aiutils import AIRequestError, format_all_metrics_response


class SessionState(dict):
    pass


def new_state():
    return SessionState(
        session_id="session-1",
        chat_history=[],
        pendingai_request=False,
        pendingai_payload=None,
        pendingai_error=None,
        readonly_mode=False,
        view_mode="chat",
        attachedmetrics=["Громкость (LUFS)"],
    )


class MetricAttachmentTests(unittest.TestCase):
    def setUp(self):
        self.dsp_context = {
            "analysis_algorithm_version": "v7",
            "analysis_mode": "master",
            "metric_units": {
                "loudness": "LUFS-I",
                "crest_factor": "dB",
            },
            "sources": {
                "master": {
                    "file_name": "mix.wav",
                    "file_id": "sha256-123",
                    "metrics": {
                        "loudness": -12.5,
                        "crest_factor": 8.2,
                    },
                }
            },
        }

    def test_attachment_snapshot_keeps_file_identity_and_selected_values(self):
        snapshot = build_metric_attachment_snapshot(
            self.dsp_context,
            ["Громкость (LUFS)", "Crest Factor (Динамика)"],
        )

        self.assertEqual(snapshot["analysis_algorithm_version"], "v7")
        self.assertEqual(snapshot["analysis_mode"], "master")
        source = snapshot["sources"]["master"]
        self.assertEqual(source["file_id"], "sha256-123")
        self.assertEqual(
            source["metrics"],
            {"loudness": -12.5, "crest_factor": 8.2},
        )
        self.assertEqual(
            snapshot["metric_units"],
            {"loudness": "LUFS-I", "crest_factor": "dB"},
        )

    def test_missing_frequency_bands_are_not_included_or_claimed_as_measured(self):
        context = build_structured_analysis_metrics(
            {
                "loudness": -12.5,
                "frequency_bands_db": None,
                "top_peaks": [],
                "spectralcentroid": float("nan"),
            },
            None,
            {"master": {"name": "mix.wav", "sha256": "a" * 64}},
            "master",
            "v7",
        )

        metrics = context["sources"]["master"]["metrics"]
        self.assertNotIn("frequency_bands_db", metrics)
        self.assertNotIn("frequency_bands_db", context["metric_units"])
        self.assertNotIn("top_peaks", metrics)
        self.assertNotIn("spectralcentroid", context["metric_units"])
        self.assertEqual(context["sources"]["master"]["file_id"], "a" * 16)
        self.assertEqual(context["analysis_algorithm_version"], "v7")

    def test_available_frequency_bands_carry_values_and_units(self):
        context = build_structured_analysis_metrics(
            {
                "loudness": -12.5,
                "frequency_bands_db": {
                    "low_20_250_hz": -25.1,
                    "mid_250_2000_hz": -30.4,
                },
            },
            None,
            {"master": {"name": "mix.wav", "sha256": "b" * 64}},
            "master",
            "v8",
        )

        self.assertEqual(
            context["sources"]["master"]["metrics"]["frequency_bands_db"][
                "low_20_250_hz"
            ],
            -25.1,
        )
        self.assertIn("frequency_bands_db", context["metric_units"])

    def test_master_and_reference_keep_independent_full_profiles(self):
        master_data = {
            "loudness": -8.0,
            "max_peak_db": -1.0,
            "frequency_bands_db": {"low_20_250_hz": -20.0},
        }
        reference_data = {
            "loudness": -12.0,
            "max_peak_db": -3.0,
            "frequency_bands_db": {"low_20_250_hz": -30.0},
        }
        context = build_structured_analysis_metrics(
            master_data,
            None,
            {
                "master": {
                    "name": "mix.wav",
                    "sha256": "a" * 64,
                    "file_id": "master-file",
                }
            },
            "master",
            "v9",
            reference_data=reference_data,
            reference_file={
                "name": "mix.wav",
                "sha256": "b" * 64,
                "file_id": "reference-file",
            },
        )

        master = context["sources"]["master"]
        reference = context["sources"]["reference"]
        self.assertEqual(master["file_id"], "master-file")
        self.assertEqual(reference["file_id"], "reference-file")
        self.assertEqual(master["metrics"]["loudness"], -8.0)
        self.assertEqual(reference["metrics"]["loudness"], -12.0)
        self.assertEqual(master["metrics"]["frequency_bands_db"]["low_20_250_hz"], -20.0)
        self.assertEqual(
            reference["metrics"]["frequency_bands_db"]["low_20_250_hz"],
            -30.0,
        )
        self.assertEqual(
            [(item["role"], item["file_id"]) for item in context["profiles"]],
            [("master", "master-file"), ("reference", "reference-file")],
        )
        self.assertTrue(
            all(
                item["algorithm_version"] == "v9"
                and item["metric_units"]["loudness"] == "LUFS-I"
                and item["analysis_status"] == "completed"
                for item in context["profiles"]
            )
        )

    def test_new_attachment_context_includes_all_active_profiles_and_drops_excluded(self):
        base_context = build_structured_analysis_metrics(
            None,
            {"vocal": {"loudness": -9.0}},
            {
                "vocal": {
                    "name": "legacy-vocal.wav",
                    "file_id": "legacy-vocal",
                    "sha256": "c" * 64,
                }
            },
            "stems",
            "v8",
            attachment_profiles={
                "master-file": {
                    "file_id": "master-file",
                    "filename": "mix.wav",
                    "role": "track",
                    "algorithm_version": "v8",
                    "status": "completed",
                    "result": {"loudness": -20.0},
                },
                "excluded-file": {
                    "file_id": "excluded-file",
                    "filename": "old.wav",
                    "role": "track",
                    "algorithm_version": "v8",
                    "status": "completed",
                    "result": {"loudness": -30.0},
                },
            },
        )
        context = build_active_attachment_context(
            {
                "master-file": {
                    "file_id": "master-file",
                    "filename": "mix.wav",
                    "role": "track",
                    "algorithm_version": "v9",
                    "status": "completed",
                    "result": {"loudness": -8.0},
                },
                "reference-file": {
                    "file_id": "reference-file",
                    "filename": "reference.wav",
                    "role": "reference",
                    "algorithm_version": "v9",
                    "status": "completed",
                    "result": {"loudness": -12.0},
                },
            },
            "master",
            "v9",
            base_context=base_context,
            registered_attachment_ids={
                "master-file",
                "reference-file",
                "excluded-file",
            },
        )

        profiles = {profile["file_id"]: profile for profile in context["profiles"]}
        self.assertEqual(
            set(profiles),
            {"legacy-vocal", "master-file", "reference-file"},
        )
        self.assertEqual(profiles["master-file"]["role"], "master")
        self.assertEqual(
            profiles["master-file"]["metrics"]["loudness"],
            -8.0,
        )
        self.assertEqual(
            profiles["reference-file"]["metrics"]["loudness"],
            -12.0,
        )

    def test_failed_reference_is_explicit_and_never_reported_as_analyzed(self):
        context = build_structured_analysis_metrics(
            None,
            None,
            {},
            "master",
            "v9",
            attachment_profiles={
                "reference-file": {
                    "file_id": "reference-file",
                    "filename": "ref.wav",
                    "role": "reference",
                    "sha256": "c" * 64,
                    "algorithm_version": "v9",
                    "status": "failed",
                    "error": "повреждённый файл",
                }
            },
        )
        reference = context["sources"]["reference"]
        self.assertEqual(reference["analysis_status"], "failed")
        self.assertEqual(reference["metrics"], {})
        self.assertIn(
            "повреждённый файл",
            format_all_metrics_response(context, "Покажи DSP"),
        )
        self.assertNotIn("Интегральная громкость |", format_all_metrics_response(context, "Покажи DSP"))

    def test_profiles_with_duplicate_names_keep_file_ids_and_metrics_separate(self):
        context = build_structured_analysis_metrics(
            None,
            None,
            {},
            "chat",
            "v9",
            attachment_profiles={
                "beat-1": {
                    "file_id": "beat-1",
                    "filename": "stem.wav",
                    "role": "stem",
                    "algorithm_version": "v9",
                    "status": "completed",
                    "result": {"loudness": -5.0},
                },
                "beat-2": {
                    "file_id": "beat-2",
                    "filename": "stem.wav",
                    "role": "stem",
                    "algorithm_version": "v9",
                    "status": "completed",
                    "result": {"loudness": -15.0},
                },
            },
        )
        self.assertEqual(
            [profile["file_id"] for profile in context["profiles"]],
            ["beat-1", "beat-2"],
        )
        source_profiles = [
            source
            for source in context["sources"].values()
            if source.get("role") == "stem"
        ]
        self.assertEqual(
            {source["file_id"]: source["metrics"]["loudness"] for source in source_profiles},
            {"beat-1": -5.0, "beat-2": -15.0},
        )

    def test_successful_send_consumes_attachment_once_and_retry_keeps_snapshot(self):
        state = new_state()
        self.assertTrue(
            queue_chat_request(
                state,
                "Как скорректировать уровень?",
                lambda: True,
                lambda *_: True,
                "owner",
                "127.0.0.1",
                self.dsp_context,
            )
        )
        first_message = state["chat_history"][0]
        snapshot = first_message[REQUEST_MARKER]["attached_metrics_snapshot"]
        self.assertEqual(state["attachedmetrics"], [])
        self.assertEqual(
            first_message["_svedos_attached_metrics"],
            snapshot,
        )
        self.assertEqual(
            state["pendingai_payload"]["attached_metrics_snapshot"],
            snapshot,
        )

        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], lambda: True)
        )
        fail_pending_ai_request(
            state,
            state["chat_history"],
            payload,
            AIRequestError("Провайдер временно недоступен."),
        )
        restored = new_state()
        restored["attachedmetrics"] = ["Стерео-ширина"]
        restore_pending_ai_request(restored, state["chat_history"])
        self.assertTrue(
            retry_pending_ai_request(restored, state["chat_history"])
        )
        self.assertEqual(
            restored["pendingai_payload"]["attached_metrics_snapshot"],
            snapshot,
        )
        self.assertEqual(
            restored["attachedmetrics"],
            ["Стерео-ширина"],
        )

    def test_next_message_does_not_inherit_the_consumed_attachment(self):
        state = new_state()
        self.assertTrue(
            queue_chat_request(
                state,
                "Первый вопрос",
                lambda: True,
                lambda *_: True,
                "owner",
                None,
                self.dsp_context,
            )
        )
        first_payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: True,
            )
        )
        complete_pending_ai_request(
            state,
            state["chat_history"],
            first_payload,
            "Ответ",
        )

        self.assertTrue(
            queue_chat_request(
                state,
                "Следующий вопрос",
                lambda: True,
                lambda *_: True,
                "owner",
                None,
                self.dsp_context,
            )
        )
        second_message = state["chat_history"][2]
        self.assertEqual(
            second_message[REQUEST_MARKER]["attached_metrics_snapshot"][
                "selected_metrics"
            ],
            [],
        )
        self.assertEqual(state["attachedmetrics"], [])

    def test_failed_send_does_not_clear_composer_attachment(self):
        state = new_state()
        self.assertFalse(
            queue_chat_request(
                state,
                "Вопрос",
                lambda: False,
                lambda *_: True,
                "owner",
                None,
                self.dsp_context,
            )
        )

        self.assertEqual(
            state["attachedmetrics"],
            ["Громкость (LUFS)"],
        )
        self.assertEqual(
            state["chat_history"][0]["_svedos_attached_metrics"][
                "selected_metrics"
            ],
            ["Громкость (LUFS)"],
        )


if __name__ == "__main__":
    unittest.main()
