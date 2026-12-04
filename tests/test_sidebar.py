import unittest
from unittest.mock import patch

from views import sidebar


class SessionState(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


class SessionDialogStateTests(unittest.TestCase):
    def test_dismissal_clears_the_selected_session_before_next_rerun(self):
        state = SessionState(
            {
                "sessionto_manage": "session-1",
                "session_delete_confirmation_id": "session-1",
            }
        )

        with patch.object(sidebar.st, "session_state", state):
            sidebar._clear_session_dialog_state()

        self.assertIsNone(state["sessionto_manage"])
        self.assertIsNone(state["session_delete_confirmation_id"])


if __name__ == "__main__":
    unittest.main()
