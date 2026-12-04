from contextlib import nullcontext
import unittest
from unittest.mock import patch

from utils.pending_ai import REQUEST_MARKER, queue_ai_request
from views import chat as chat_view
from views.chat import _analysis_context_entries


class AnalysisContextTests(unittest.TestCase):
    def test_master_context_uses_exact_prompt_values_and_units(self):
        entries = _analysis_context_entries(
            {
                "analysis_algorithm_version": "2",
                "analysis_mode": "master",
                "metric_units": {
                    "loudness": "LUFS-I",
                    "max_peak_db": "dBFS, sample peak",
                    "true_peak_db": "dBTP, 4x oversampling estimate",
                    "top_peaks": "frequency in Hz; peak level in relative dB",
                },
                "sources": {
                    "master": {
                        "file_name": "mix.wav",
                        "file_id": "a" * 16,
                        "metrics": {
                            "loudness": -6.35,
                            "max_peak_db": -0.01,
                            "true_peak_db": 0.61,
                            "top_peaks": [(120.0, -4.5)],
                            "segment_analyses": [],
                        },
                    }
                },
            },
        )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["role"], "Мастер-трек")
        self.assertEqual(entries[0]["filename"], "mix.wav")
        self.assertEqual(entries[0]["sha256"], "a" * 16)
        rows = {metric["label"]: metric for metric in entries[0]["metrics"]}
        self.assertEqual(rows["Интегральная громкость"]["value"], "-6.35")
        self.assertEqual(rows["Интегральная громкость"]["unit"], "LUFS-I")
        self.assertEqual(rows["Пиковый уровень"]["value"], "-0.01")
        self.assertIn("dBFS", rows["Пиковый уровень"]["unit"])
        self.assertEqual(rows["True Peak"]["value"], "0.61")
        self.assertIn("dBTP", rows["True Peak"]["unit"])
        self.assertEqual(entries[0]["segments"], [])
        self.assertIn(
            "120.0 Гц (-4.5 дБ относительного уровня)",
            rows["Выраженные спектральные пики"]["value"],
        )

    def test_stem_context_keeps_beat_and_vocal_metrics_separate(self):
        entries = _analysis_context_entries(
            {
                "metric_units": {"loudness": "LUFS-I"},
                "sources": {
                    "beat": {
                        "file_name": "beat.wav",
                        "file_id": "b" * 16,
                        "metrics": {"loudness": -9.0},
                    },
                    "vocal": {
                        "file_name": "vocal.wav",
                        "file_id": "c" * 16,
                        "metrics": {"loudness": -14.0},
                    },
                },
            },
        )

        self.assertEqual([entry["role"] for entry in entries], ["Бит", "Вокал"])
        self.assertEqual(
            [entry["filename"] for entry in entries],
            ["beat.wav", "vocal.wav"],
        )
        self.assertEqual(entries[0]["metrics"][0]["value"], "-9.00")
        self.assertEqual(entries[1]["metrics"][0]["value"], "-14.00")


class PendingRequestViewTests(unittest.TestCase):
    class SessionState(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

        def __setattr__(self, key, value):
            self[key] = value

    class RerunRequested(Exception):
        pass

    def test_unexpected_handler_error_becomes_visible_retryable_failure(self):
        state = self.SessionState(
            session_id="session-1",
            chat_history=[],
            pendingai_request=False,
            pendingai_payload=None,
            pendingai_error=None,
            readonly_mode=False,
            analyzed=True,
            view_mode="chat",
        )
        self.assertTrue(
            queue_ai_request(
                state,
                "Первый вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )

        with patch.object(chat_view.st, "session_state", state), patch.object(
            chat_view.st,
            "spinner",
            return_value=nullcontext(),
        ), patch.object(
            chat_view.st,
            "rerun",
            side_effect=self.RerunRequested,
        ):
            with self.assertRaises(self.RerunRequested):
                chat_view._process_pending_request(
                    state["chat_history"],
                    lambda _: (_ for _ in ()).throw(KeyError("unexpected")),
                    lambda: True,
                )

        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "failed",
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["error_category"],
            "unexpected_error",
        )
        self.assertIn("безопасно повторить", state["pendingai_error"])
        self.assertFalse(state["pendingai_request"])
        self.assertIsNotNone(state["pendingai_payload"])
        self.assertTrue(state["analyzed"])
        self.assertEqual(state["view_mode"], "chat")

    def test_chat_message_is_rendered_before_slow_generation_starts(self):
        state = self.SessionState(
            session_id="session-1",
            chat_history=[],
            pendingai_request=False,
            pendingai_payload=None,
            pendingai_error=None,
            readonly_mode=False,
        )
        self.assertTrue(
            queue_ai_request(
                state,
                "Первый onboarding вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        events = []

        def chat_message(role):
            events.append(f"rendered_{role}")
            return nullcontext()

        def generate(_):
            events.append("generation_started")
            return "AI ответ"

        with patch.object(chat_view.st, "session_state", state), patch.object(
            chat_view.st,
            "subheader",
        ), patch.object(
            chat_view.st,
            "container",
            return_value=nullcontext(),
        ), patch.object(
            chat_view.st,
            "chat_message",
            side_effect=chat_message,
        ), patch.object(
            chat_view.st,
            "write",
        ), patch.object(
            chat_view.st,
            "button",
            return_value=False,
        ), patch.object(
            chat_view.st,
            "progress",
        ), patch.object(
            chat_view.st,
            "chat_input",
            return_value=None,
        ), patch.object(
            chat_view.st,
            "spinner",
            return_value=nullcontext(),
        ), patch.object(
            chat_view.st,
            "rerun",
            side_effect=self.RerunRequested,
        ):
            with self.assertRaises(self.RerunRequested):
                chat_view.render_chat(
                    state["chat_history"],
                    "Рэп",
                    generate,
                    lambda: True,
                    session_id="session-1",
                    show_analysis_context=False,
                )

        self.assertLess(
            events.index("rendered_user"),
            events.index("generation_started"),
        )
        self.assertEqual(
            state["chat_history"][0]["content"],
            "Первый onboarding вопрос",
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "completed",
        )


if __name__ == "__main__":
    unittest.main()
