import unittest

from utils.aiutils import AIRequestError
from utils.pending_ai import (
    REQUEST_MARKER,
    abandon_pending_ai_request,
    begin_pending_ai_request,
    complete_pending_ai_request,
    fail_pending_ai_request,
    queue_ai_request,
    restore_pending_ai_request,
    resume_queued_ai_request,
    retry_pending_ai_request,
)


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
    )


class PendingAIRequestTests(unittest.TestCase):
    def test_first_request_is_persisted_and_processed_once(self):
        state = new_state()
        saves = []
        calls = []

        self.assertTrue(
            queue_ai_request(
                state,
                "Проанализируй трек",
                "initial",
                lambda: saves.append("queued") or True,
                lambda *_: True,
                "owner",
            )
        )
        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: saves.append("processing") or True,
            )
        )
        answer = "Начнём с баланса уровней."
        calls.append(payload["request_id"])
        complete_pending_ai_request(
            state,
            state["chat_history"],
            payload,
            answer,
        )
        saves.append("complete")

        self.assertEqual(len(calls), 1)
        self.assertEqual(
            [message["role"] for message in state["chat_history"]],
            ["user", "assistant"],
        )
        self.assertEqual(state["chat_history"][-1]["content"], answer)
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "completed",
        )
        self.assertEqual(saves, ["queued", "processing", "complete"])
        self.assertIsNone(state["pendingai_payload"])

    def test_duplicate_click_does_not_append_or_persist_another_request(self):
        state = new_state()
        saves = []

        def persist():
            saves.append(True)
            return True

        enqueue = lambda: queue_ai_request(
            state,
            "Первый вопрос",
            "initial",
            persist,
            lambda *_: True,
            "owner",
        )

        self.assertTrue(enqueue())
        first_id = state["pendingai_payload"]["request_id"]
        self.assertFalse(enqueue())

        self.assertEqual(
            sum(message["role"] == "user" for message in state["chat_history"]),
            1,
        )
        self.assertEqual(len(saves), 1)
        self.assertEqual(state["pendingai_payload"]["request_id"], first_id)
        self.assertIn("не завершён", state["pendingai_error"])

    def test_queued_first_request_survives_multiple_reruns_and_runs_once(self):
        state = new_state()
        calls = []
        persist = lambda: True
        self.assertTrue(
            queue_ai_request(
                state,
                "Первый вопрос после загрузки",
                "initial",
                persist,
                lambda *_: True,
                "owner",
            )
        )
        request_id = state["pendingai_payload"]["request_id"]

        for _ in range(3):
            restore_pending_ai_request(state, state["chat_history"])
            self.assertTrue(state["pendingai_request"])
            self.assertEqual(
                state["pendingai_payload"]["request_id"],
                request_id,
            )

        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], persist)
        )
        calls.append(request_id)
        complete_pending_ai_request(
            state,
            state["chat_history"],
            state["pendingai_payload"],
            "Первый ответ.",
        )
        self.assertFalse(
            begin_pending_ai_request(state, state["chat_history"], persist)
        )
        self.assertEqual(calls, [request_id])
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "completed",
        )

    def test_switching_session_cannot_start_another_sessions_request(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        state["session_id"] = "session-2"

        self.assertFalse(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: True,
            )
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "queued",
        )
        self.assertIn("другая сессия", state["pendingai_error"])

    def test_retry_attempt_number_and_failure_detail_survive_restore(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], lambda: True)
        )
        error = RuntimeError("HTTP 429: попробуйте позже")
        fail_pending_ai_request(state, state["chat_history"], payload, error)

        restored = new_state()
        restore_pending_ai_request(restored, state["chat_history"])
        self.assertEqual(restored["pendingai_error"], str(error))
        self.assertTrue(
            retry_pending_ai_request(restored, state["chat_history"])
        )
        self.assertEqual(
            restored["pendingai_payload"]["attempt"],
            2,
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["attempt"],
            2,
        )

    def test_failed_preflight_persistence_leaves_request_queued(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        marker = state["chat_history"][0][REQUEST_MARKER]

        self.assertFalse(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: False,
            )
        )

        self.assertEqual(marker["status"], "queued")
        self.assertFalse(state["pendingai_request"])
        self.assertIsNotNone(state["pendingai_payload"])

    def test_provider_error_preserves_request_for_retry_without_duplicate_user(self):
        state = new_state()
        persist = lambda: True
        self.assertTrue(
            queue_ai_request(
                state,
                "Первый вопрос",
                "initial",
                persist,
                lambda *_: True,
                "owner",
            )
        )
        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], persist)
        )

        self.assertTrue(
            fail_pending_ai_request(
                state,
                state["chat_history"],
                payload,
                RuntimeError("Провайдер временно недоступен."),
            )
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "failed",
        )
        self.assertFalse(state["pendingai_request"])
        self.assertIn("недоступен", state["pendingai_error"])

        restored = new_state()
        restore_pending_ai_request(restored, state["chat_history"])
        self.assertFalse(restored["pendingai_request"])
        self.assertEqual(
            restored["pendingai_payload"]["request_id"],
            payload["request_id"],
        )
        self.assertTrue(
            retry_pending_ai_request(restored, state["chat_history"])
        )
        self.assertTrue(
            begin_pending_ai_request(
                restored,
                state["chat_history"],
                persist,
            )
        )
        complete_pending_ai_request(
            restored,
            state["chat_history"],
            restored["pendingai_payload"],
            "Повторный ответ.",
        )

        self.assertEqual(
            sum(message["role"] == "user" for message in state["chat_history"]),
            1,
        )
        self.assertEqual(
            sum(
                message.get("_svedos_request_id") == payload["request_id"]
                for message in state["chat_history"]
            ),
            1,
        )

    def test_reload_resumes_queued_request_but_requires_confirmation_for_processing(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Вопрос",
                "initial",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        queued_history = [message.copy() for message in state["chat_history"]]

        resumed = new_state()
        restore_pending_ai_request(resumed, queued_history)
        self.assertTrue(resumed["pendingai_request"])

        marker = queued_history[0][REQUEST_MARKER]
        marker["status"] = "processing"
        interrupted = new_state()
        restore_pending_ai_request(interrupted, queued_history)
        self.assertFalse(interrupted["pendingai_request"])
        self.assertIn("мог уже получить", interrupted["pendingai_error"])

    def test_failed_queue_keeps_message_visible_but_does_not_start_generation(self):
        state = new_state()
        self.assertFalse(
            queue_ai_request(
                state,
                "Вопрос",
                "initial",
                lambda: False,
                lambda *_: True,
                "owner",
            )
        )

        self.assertEqual(len(state["chat_history"]), 1)
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "queued",
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["blocked_reason"],
            "session_persist_failed",
        )
        self.assertIsNotNone(state["pendingai_payload"])
        self.assertFalse(state["pendingai_request"])

    def test_persistence_failure_keeps_one_queued_message_until_save_retry(self):
        state = new_state()
        self.assertFalse(
            queue_ai_request(
                state,
                "Первый onboarding вопрос",
                "initial",
                lambda: False,
                lambda *_: True,
                "owner",
            )
        )
        self.assertEqual(len(state["chat_history"]), 1)
        marker = state["chat_history"][0][REQUEST_MARKER]
        self.assertEqual(marker["status"], "queued")
        self.assertEqual(
            marker["blocked_reason"],
            "session_persist_failed",
        )
        self.assertFalse(state["pendingai_request"])
        self.assertEqual(
            state["pendingai_payload"]["error_category"],
            "session_persist_failed",
        )

        restored = new_state()
        restore_pending_ai_request(restored, state["chat_history"])
        self.assertFalse(restored["pendingai_request"])
        self.assertEqual(len(state["chat_history"]), 1)

        self.assertFalse(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: True,
            )
        )
        self.assertFalse(state["pendingai_request"])
        self.assertTrue(
            resume_queued_ai_request(state, state["chat_history"])
        )
        self.assertTrue(state["pendingai_request"])
        self.assertTrue(
            begin_pending_ai_request(
                state,
                state["chat_history"],
                lambda: True,
            )
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "processing",
        )

    def test_unrecoverable_context_request_can_be_abandoned_without_deleting_message(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Слишком длинный запрос",
                "chat",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], lambda: True)
        )
        fail_pending_ai_request(
            state,
            state["chat_history"],
            payload,
            AIRequestError(
                "Контекст не помещается",
                category="context_length_exceeded",
            ),
        )

        self.assertTrue(
            abandon_pending_ai_request(
                state,
                state["chat_history"],
                lambda: True,
            )
        )
        message = state["chat_history"][0]
        self.assertEqual(message["content"], "Слишком длинный запрос")
        self.assertEqual(message[REQUEST_MARKER]["status"], "abandoned")
        self.assertIsNone(state["pendingai_payload"])
        self.assertIsNone(state["pendingai_error"])

        self.assertTrue(
            queue_ai_request(
                state,
                "Новый короткий вопрос",
                "chat",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        self.assertEqual(len(state["chat_history"]), 2)

    def test_failed_abandon_persistence_keeps_request_retryable(self):
        state = new_state()
        self.assertTrue(
            queue_ai_request(
                state,
                "Вопрос",
                "chat",
                lambda: True,
                lambda *_: True,
                "owner",
            )
        )
        payload = state["pendingai_payload"]
        self.assertTrue(
            begin_pending_ai_request(state, state["chat_history"], lambda: True)
        )
        fail_pending_ai_request(
            state,
            state["chat_history"],
            payload,
            AIRequestError(
                "Контекст не помещается",
                category="context_length_exceeded",
            ),
        )

        self.assertFalse(
            abandon_pending_ai_request(
                state,
                state["chat_history"],
                lambda: False,
            )
        )
        self.assertEqual(
            state["chat_history"][0][REQUEST_MARKER]["status"],
            "failed",
        )
        self.assertEqual(state["pendingai_payload"]["request_id"], payload["request_id"])
        self.assertIn("Не удалось сохранить", state["pendingai_error"])


if __name__ == "__main__":
    unittest.main()
