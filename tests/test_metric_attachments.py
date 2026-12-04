import unittest

from utils.dsp_context import build_structured_analysis_metrics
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
from utils.aiutils import AIRequestError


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
