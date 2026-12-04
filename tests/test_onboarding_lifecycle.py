import unittest

from utils.onboarding_lifecycle import (
    begin_onboarding_action,
    finish_onboarding_action,
)
from utils.pending_ai import queue_ai_request


class OnboardingLifecycleTests(unittest.TestCase):
    def test_repeated_handling_of_one_action_reuses_session_identity(self):
        state = {}
        created_sessions = []

        def create_session_id():
            session_id = f"session-{len(created_sessions) + 1}"
            created_sessions.append(session_id)
            return session_id

        first_action, first_session, first_created = begin_onboarding_action(
            state,
            create_session_id,
        )
        second_action, second_session, second_created = begin_onboarding_action(
            state,
            create_session_id,
        )

        self.assertTrue(first_created)
        self.assertFalse(second_created)
        self.assertEqual(first_action, second_action)
        self.assertEqual(first_session, second_session)
        self.assertEqual(created_sessions, ["session-1"])

    def test_explicit_new_onboarding_resets_the_action_and_session(self):
        state = {}
        counter = iter(("session-1", "session-2"))
        create_session_id = lambda: next(counter)

        first_action, first_session, _ = begin_onboarding_action(
            state,
            create_session_id,
        )
        self.assertTrue(
            finish_onboarding_action(state, first_action, queued=True)
        )
        state["onboarding_action"] = None
        state["session_id"] = None

        second_action, second_session, created = begin_onboarding_action(
            state,
            create_session_id,
        )

        self.assertTrue(created)
        self.assertNotEqual(first_action, second_action)
        self.assertNotEqual(first_session, second_session)

    def test_two_fast_clicks_keep_one_session_and_one_request(self):
        state = {
            "chat_history": [],
            "pendingai_request": False,
            "pendingai_payload": None,
            "pendingai_error": None,
            "readonly_mode": False,
            "view_mode": "chat",
        }
        created_sessions = []

        def create_session_id():
            session_id = f"session-{len(created_sessions) + 1}"
            created_sessions.append(session_id)
            return session_id

        first_action, first_session, first_created = begin_onboarding_action(
            state,
            create_session_id,
            {"track": "first.wav"},
        )
        first_queued = queue_ai_request(
            state,
            "Первый onboarding вопрос",
            "initial",
            lambda: True,
            lambda *_: True,
            "owner",
        )
        finish_onboarding_action(state, first_action, first_queued)

        second_action, second_session, second_created = begin_onboarding_action(
            state,
            create_session_id,
            {"track": "second.wav"},
        )
        second_queued = queue_ai_request(
            state,
            "Второй onboarding вопрос",
            "initial",
            lambda: True,
            lambda *_: True,
            "owner",
        )

        self.assertTrue(first_created)
        self.assertTrue(first_queued)
        self.assertFalse(second_created)
        self.assertFalse(second_queued)
        self.assertEqual(first_action, second_action)
        self.assertEqual(first_session, second_session)
        self.assertEqual(created_sessions, ["session-1"])
        self.assertEqual(len(state["chat_history"]), 1)
        self.assertEqual(
            state["pendingai_payload"]["session_id"],
            "session-1",
        )
        self.assertEqual(
            state["chat_history"][0]["content"],
            "Первый onboarding вопрос",
        )


if __name__ == "__main__":
    unittest.main()
