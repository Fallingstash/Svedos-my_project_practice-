from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from utils.pending_ai import REQUEST_MARKER, queue_ai_request
from views import chat as chat_view
from views.chat import (
    _analysis_context_entries,
    _chat_history_container_key,
    ensure_new_session_welcome,
)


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

    def test_new_empty_session_gets_one_welcome_without_rerun_duplicates(self):
        history = []

        self.assertTrue(
            ensure_new_session_welcome(history, True, "Привет! Я OwnFlow.")
        )
        self.assertFalse(
            ensure_new_session_welcome(history, True, "Привет! Я OwnFlow.")
        )

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["role"], "assistant")
        self.assertTrue(history[0]["_svedos_welcome"])
        self.assertFalse(ensure_new_session_welcome([], False, "welcome"))

    def test_assistant_analytics_resolve_only_matching_request_attachments(self):
        history = [
            {
                "role": "user",
                "content": "Проанализируй",
                REQUEST_MARKER: {
                    "id": "request-1",
                    "attachments_snapshot": [
                        {"file_id": "file-1"},
                        {"file_id": "file-1"},
                    ],
                },
                "_svedos_attachments": [{"file_id": "file-1"}],
            },
            {
                "role": "assistant",
                "content": "Результат",
                "_svedos_request_id": "request-1",
            },
            {
                "role": "assistant",
                "content": "Другой ответ",
                "_svedos_request_id": "request-2",
            },
        ]

        self.assertEqual(
            chat_view._assistant_analysis_file_ids(history[1], history),
            ["file-1"],
        )
        self.assertEqual(
            chat_view._assistant_analysis_file_ids(history[2], history),
            [],
        )
        self.assertEqual(
            chat_view._assistant_analysis_file_ids(
                {
                    "role": "assistant",
                    "_svedos_request_id": "request-1",
                    "_svedos_analysis_snapshot": [],
                },
                history,
            ),
            [],
        )

    def test_welcome_does_not_count_as_chat_content_for_consolidation(self):
        welcome = {
            "role": "assistant",
            "content": "Привет! Я OwnFlow.",
            "_svedos_welcome": True,
        }

        self.assertFalse(chat_view._has_non_welcome_messages([welcome]))
        self.assertTrue(
            chat_view._has_non_welcome_messages(
                [welcome, {"role": "user", "content": "Нужна помощь"}]
            )
        )

    def test_chat_container_key_stays_stable_as_history_grows(self):
        history = [{"role": "user", "content": "Вопрос"}]
        initial_key = _chat_history_container_key("session-1")

        self.assertEqual(
            _chat_history_container_key("session-1"),
            initial_key,
        )
        history.append({"role": "assistant", "content": "Ответ"})
        self.assertEqual(
            _chat_history_container_key("session-1"),
            initial_key,
        )
        self.assertNotEqual(
            _chat_history_container_key("session-2"),
            _chat_history_container_key("session-1"),
        )

    def test_application_does_not_issue_programmatic_scroll_commands(self):
        source_paths = (
            Path(chat_view.__file__),
            Path(chat_view.__file__).parents[1] / "app.py",
        )

        for source_path in source_paths:
            source = source_path.read_text(encoding="utf-8")
            for scroll_command in ("scrollIntoView", "scrollTo", "scrollTop"):
                with self.subTest(path=source_path.name, command=scroll_command):
                    self.assertNotIn(scroll_command, source)


class ChatSubmissionTests(unittest.TestCase):
    class SessionState(dict):
        pass

    def test_submit_callback_preserves_message_and_suppresses_duplicate_event(self):
        state = self.SessionState(
            session_id="session-1",
            chat_composer_2=SimpleNamespace(
                text="Первая строка\nВторая строка",
                files=[SimpleNamespace(name="mix.wav")],
            ),
        )

        with patch.object(chat_view.st, "session_state", state):
            chat_view._capture_chat_submission("chat_composer_2")
            first_submission = state["pending_chat_submission"]
            request_id = first_submission["request_id"]

            state["chat_composer_2"] = None
            chat_view._capture_chat_submission("chat_composer_2")

        self.assertEqual(
            first_submission["question"],
            "Первая строка\nВторая строка",
        )
        self.assertEqual(
            first_submission["attachments"][0].name,
            "mix.wav",
        )
        self.assertEqual(
            state["pending_chat_submission"]["request_id"],
            request_id,
        )
        self.assertEqual(
            state["pending_chat_submission"]["status"],
            "captured",
        )

    def test_falsy_chat_input_value_is_not_mistaken_for_no_submission(self):
        class FalsyChatInput:
            text = "Проверь читаемость вокала"
            files = []

            def __bool__(self):
                return False

        state = self.SessionState()

        self.assertFalse(bool(FalsyChatInput()))
        self.assertTrue(
            chat_view._store_chat_submission(
                state,
                FalsyChatInput(),
                "session-1",
            )
        )
        self.assertEqual(
            state["pending_chat_submission"]["question"],
            "Проверь читаемость вокала",
        )

    def test_empty_submission_does_not_create_a_chat_message(self):
        state = self.SessionState()

        self.assertFalse(
            chat_view._store_chat_submission(
                state,
                SimpleNamespace(text="  ", files=[]),
                "session-1",
            )
        )
        self.assertNotIn("pending_chat_submission", state)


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
        chat_input_options = []

        def chat_message(role):
            events.append(f"rendered_{role}")
            return nullcontext()

        def render_chat_input(*_args, **kwargs):
            events.append("composer_rendered")
            chat_input_options.append(kwargs)
            return None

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
            side_effect=render_chat_input,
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
        self.assertLess(
            events.index("composer_rendered"),
            events.index("generation_started"),
        )
        self.assertTrue(chat_input_options[0]["disabled"])
        self.assertEqual(
            state["chat_history"][0]["content"],
            "Первый onboarding вопрос",
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "completed",
        )

    def test_submit_renders_stable_user_draft_before_returning_to_upload_flow(self):
        state = self.SessionState(
            session_id="session-1",
            chat_history=[],
            attachedmetrics=[],
            pendingai_request=False,
            pendingai_payload=None,
            pendingai_error=None,
            readonly_mode=False,
            chat_upload_generation=0,
        )
        events = []
        active_containers = []
        container_options = []
        chat_input_options = []
        chat_input_value = SimpleNamespace(
            text="Проверь этот микс",
            files=[SimpleNamespace(name="mix.wav")],
        )
        chat_input_values = [chat_input_value, None]

        class TrackingContainer:
            def __init__(self, name):
                self.name = name

            def __enter__(self):
                active_containers.append(self.name)
                return self

            def __exit__(self, *_args):
                active_containers.pop()

        def create_container(*_args, **kwargs):
            container_options.append(kwargs)
            name = (
                "history"
                if kwargs.get("height") == 820
                else "composer"
            )
            return TrackingContainer(name)

        def create_placeholder():
            parent = active_containers[-1] if active_containers else None
            events.append(f"placeholder:{parent}")
            return SimpleNamespace(
                container=lambda: TrackingContainer(parent)
            )

        def render_message(role):
            parent = active_containers[-1] if active_containers else None
            events.append(f"message:{role}:in:{parent}")
            return nullcontext()

        columns = [
            SimpleNamespace(
                button=lambda *args, **kwargs: (
                    events.append("consolidate") or False
                )
            ),
            SimpleNamespace(
                caption=lambda *args, **kwargs: events.append("limit")
            ),
        ]

        with patch.object(chat_view.st, "session_state", state), patch.object(
            chat_view.st, "subheader"
        ), patch.object(
            chat_view.st, "caption"
        ), patch.object(
            chat_view.st, "button", return_value=False
        ), patch.object(
            chat_view.st, "container", side_effect=create_container
        ), patch.object(
            chat_view.st, "empty", side_effect=create_placeholder
        ), patch.object(
            chat_view.st, "chat_message",
            side_effect=render_message,
        ), patch.object(
            chat_view.st, "write"
        ), patch.object(
            chat_view.st, "chat_input",
            side_effect=lambda *args, **kwargs: (
                events.append("composer")
                or chat_input_options.append(kwargs)
                or chat_input_values.pop(0)
            ),
        ), patch.object(
            chat_view.st, "columns", return_value=columns
        ):
            result = chat_view.render_chat(
                state["chat_history"],
                "Рэп",
                session_id="session-1",
                show_analysis_context=False,
            )
            repeated_result = chat_view.render_chat(
                state["chat_history"],
                "Рэп",
                session_id="session-1",
                show_analysis_context=False,
            )

        self.assertEqual(result["action"], "send")
        self.assertEqual(repeated_result["request_id"], result["request_id"])
        self.assertTrue(chat_input_options[1]["disabled"])
        self.assertEqual(len(state["chat_history"]), 1)
        draft = state["chat_history"][0]
        self.assertEqual(draft["content"], "Проверь этот микс")
        self.assertEqual(draft[REQUEST_MARKER]["status"], "preparing")
        self.assertEqual(
            draft["_svedos_attachments"][0]["name"],
            "mix.wav",
        )
        self.assertIn("placeholder:history", events)
        self.assertIn("message:user:in:history", events)
        history_options = next(
            options for options in container_options
            if options.get("height") == 820
        )
        self.assertFalse(history_options["autoscroll"])
        self.assertLess(
            events.index("composer"),
            events.index("message:user:in:history"),
        )
        self.assertLess(events.index("composer"), events.index("consolidate"))
        self.assertLess(events.index("consolidate"), events.index("limit"))
        self.assertIs(
            chat_input_options[0]["on_submit"],
            chat_view._capture_chat_submission,
        )
        self.assertEqual(
            chat_input_options[0]["args"],
            ("chat_composer_0",),
        )

    def test_turn_analytics_follow_assistant_response_and_debug_is_hidden(self):
        state = self.SessionState(
            session_id="session-1",
            chat_history=[
                {"role": "user", "content": "Проверь микс"},
                {
                    "role": "assistant",
                    "content": "Вот результаты.",
                    "_svedos_request_id": "request-1",
                    "_svedos_analysis_file_ids": ["file-1"],
                },
            ],
            attachedmetrics=[],
            pendingai_request=False,
            pendingai_payload=None,
            pendingai_error=None,
            readonly_mode=False,
            active_attachment_ids=[],
            attachment_registry=[],
        )
        events = []
        columns = [
            SimpleNamespace(button=lambda *args, **kwargs: False),
            SimpleNamespace(caption=lambda *args, **kwargs: None),
        ]

        with patch.object(chat_view.st, "session_state", state), patch.object(
            chat_view.st, "subheader"
        ), patch.object(
            chat_view.st, "caption"
        ), patch.object(
            chat_view.st, "container", return_value=nullcontext()
        ), patch.object(
            chat_view.st,
            "chat_message",
            side_effect=lambda role: (
                events.append(f"message:{role}") or nullcontext()
            ),
        ), patch.object(
            chat_view.st, "write"
        ), patch.object(
            chat_view.st, "empty", return_value=SimpleNamespace()
        ), patch.object(
            chat_view.st, "chat_input", return_value=None
        ), patch.object(
            chat_view.st, "columns", return_value=columns
        ), patch.object(
            chat_view,
            "render_turn_audio_analytics",
            side_effect=lambda *_args, **_kwargs: events.append(
                "turn_analytics"
            ),
        ), patch.object(
            chat_view,
            "_render_analysis_context",
        ) as debug_context:
            chat_view.render_chat(
                state["chat_history"],
                "Рэп",
                session_id="session-1",
            )

        self.assertLess(
            events.index("message:assistant"),
            events.index("turn_analytics"),
        )
        debug_context.assert_not_called()

    def test_only_latest_snapshot_has_file_management_controls(self):
        master = {
            "file_id": "master-id",
            "role": "track",
            "analysis_profile": {},
        }
        reference = {
            "file_id": "reference-id",
            "role": "reference",
            "analysis_profile": {},
        }
        history = [
            {"role": "user", "content": "Проверь мастер"},
            {
                "role": "assistant",
                "content": "Анализ мастера",
                "_svedos_request_id": "master-request",
                "_svedos_analysis_snapshot": [master],
            },
            {"role": "user", "content": "Добавил референс"},
            {
                "role": "assistant",
                "content": "Сравнение",
                "_svedos_request_id": "reference-request",
                "_svedos_analysis_snapshot": [master, reference],
            },
        ]
        state = self.SessionState(
            session_id="session-1",
            chat_history=history,
            attachedmetrics=[],
            pendingai_request=False,
            pendingai_payload=None,
            pendingai_error=None,
            readonly_mode=False,
            active_attachment_ids=["master-id", "reference-id"],
            attachment_registry=[],
        )
        management_states = []
        columns = [
            SimpleNamespace(button=lambda *args, **kwargs: False),
            SimpleNamespace(caption=lambda *args, **kwargs: None),
        ]

        with patch.object(chat_view.st, "session_state", state), patch.object(
            chat_view.st, "subheader"
        ), patch.object(
            chat_view.st, "caption"
        ), patch.object(
            chat_view.st, "container", return_value=nullcontext()
        ), patch.object(
            chat_view.st,
            "chat_message",
            side_effect=lambda _role: nullcontext(),
        ), patch.object(
            chat_view.st, "write"
        ), patch.object(
            chat_view.st, "empty", return_value=SimpleNamespace()
        ), patch.object(
            chat_view.st, "chat_input", return_value=None
        ), patch.object(
            chat_view.st, "columns", return_value=columns
        ), patch.object(
            chat_view,
            "render_turn_audio_analytics",
            side_effect=lambda *_args, **kwargs: management_states.append(
                kwargs["allow_file_management"]
            ),
        ):
            chat_view.render_chat(
                history,
                "Рэп",
                session_id="session-1",
            )

        self.assertEqual(management_states, [False, True])


if __name__ == "__main__":
    unittest.main()
