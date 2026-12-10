import unittest
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

from views import sidebar


class SessionState(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


class RerunRequested(Exception):
    pass


class FakeColumn:
    def __init__(self, clicked_keys, popover_keys, popover_labels):
        self.clicked_keys = clicked_keys
        self.popover_keys = popover_keys
        self.popover_labels = popover_labels

    def button(self, _label, key=None, **_kwargs):
        return key in self.clicked_keys

    def popover(self, label, **kwargs):
        self.popover_keys.append(kwargs.get("key"))
        self.popover_labels.append(label)
        return nullcontext()


class SessionListTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(
            {
                "user_id": "owner-1",
                "session_id": "active-session",
                "session_list_offset": 0,
                "session_delete_confirmation_id": None,
                "session_rename_id": None,
                "session_share_confirmation_id": None,
                "session_share_revoke_confirmation_id": None,
                "session_share_copy_request_id": None,
                "session_share_links": {},
                "chat_upload_generation": 0,
            }
        )
        self.query_params = {}
        self.sessions = [
            {
                "id": "session-1",
                "display_name": "Mix",
                "track_name": "mix.wav",
                "created_at": "2026-01-01T10:00:00+00:00",
                "share_enabled": False,
            }
        ]
        self.button_calls = []
        self.popover_keys = []
        self.popover_labels = []

    def render_list(self, clicked_keys):
        columns = [
            FakeColumn(clicked_keys, self.popover_keys, self.popover_labels),
            FakeColumn(clicked_keys, self.popover_keys, self.popover_labels),
        ]

        def global_button(_label, **kwargs):
            key = kwargs.get("key")
            self.button_calls.append(key)
            return key in clicked_keys

        return (
            patch.object(sidebar.st, "session_state", self.state),
            patch.object(sidebar.st, "query_params", self.query_params),
            patch.object(
                sidebar.st,
                "container",
                side_effect=lambda **_kwargs: nullcontext(),
            ),
            patch.object(sidebar.st, "columns", return_value=columns),
            patch.object(sidebar.st, "button", side_effect=global_button),
            patch.object(sidebar.st, "rerun", side_effect=RerunRequested),
            patch.object(sidebar.st, "caption"),
            patch.object(sidebar.st, "warning"),
            patch.object(sidebar.st, "error"),
            patch.object(sidebar, "list_sessions", return_value=self.sessions),
        )

    def apply_patches(self, patchers):
        stack = ExitStack()
        for patcher in patchers:
            stack.enter_context(patcher)
        return stack

    def test_clicking_session_title_activates_selected_session(self):
        patches = self.render_list({"open_session_session-1"})
        with self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        self.assertEqual(self.query_params["sessionid"], "session-1")

    def test_opening_session_menu_does_not_switch_active_session(self):
        patches = self.render_list({"rename_session_session-1"})
        with self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        self.assertEqual(self.state["session_id"], "active-session")
        self.assertEqual(self.state["session_rename_id"], "session-1")
        self.assertNotIn("sessionid", self.query_params)

    def test_action_popover_keys_are_stable_and_unique_per_session(self):
        self.sessions.append(
            {
                "id": "session-2",
                "display_name": "Second mix",
                "track_name": "second.wav",
                "created_at": "2026-01-02T10:00:00+00:00",
                "share_enabled": False,
            }
        )
        patches = self.render_list(set())
        with self.apply_patches(patches):
            sidebar._render_session_list.__wrapped__()

        self.assertEqual(
            self.popover_keys,
            ["session_actions_session-1", "session_actions_session-2"],
        )
        self.assertEqual(
            self.popover_labels,
            ["Действия с сессией", "Действия с сессией"],
        )

    def test_delete_menu_action_only_opens_confirmation(self):
        patches = self.render_list({"request_delete_session_session-1"})
        with patch.object(sidebar, "delete_session") as delete_session:
            with self.apply_patches(patches):
                with self.assertRaises(RerunRequested):
                    sidebar._render_session_list.__wrapped__()

        self.assertEqual(
            self.state["session_delete_confirmation_id"],
            "session-1",
        )
        self.assertEqual(self.state["session_id"], "active-session")
        delete_session.assert_not_called()

    def test_existing_share_is_not_recreated_when_menu_opens(self):
        self.sessions[0]["share_enabled"] = True
        buttons = self.render_list(set())
        with patch.object(
            sidebar,
            "create_share_token",
        ) as create_share, self.apply_patches(buttons):
            sidebar._render_session_list.__wrapped__()

        create_share.assert_not_called()
        self.assertNotIn(
            "request_share_session_session-1",
            self.button_calls,
        )

    def test_copy_existing_share_requests_copy_without_creating_a_token(self):
        self.sessions[0]["share_enabled"] = True
        self.state["session_share_links"]["session-1"] = (
            "https://svedos.example/?share=existing-token"
        )
        patches = self.render_list({"copy_session_link_session-1"})
        with patch.object(
            sidebar,
            "create_share_token",
        ) as create_share, self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        create_share.assert_not_called()
        self.assertEqual(
            self.state["session_share_copy_request_id"],
            "session-1",
        )

    def test_rename_saves_inline_and_updates_active_title(self):
        self.state["session_id"] = "session-1"
        self.state["session_rename_id"] = "session-1"
        patches = self.render_list(set())
        patches += (
            patch.object(sidebar.st, "form", return_value=nullcontext()),
            patch.object(sidebar.st, "text_input", return_value="New title"),
            patch.object(
                sidebar.st,
                "form_submit_button",
                side_effect=lambda label, **_kwargs: label == "Сохранить",
            ),
        )
        with patch.object(
            sidebar,
            "rename_session",
        ) as rename, self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        rename.assert_called_once_with("session-1", "owner-1", "New title")
        self.assertEqual(self.state["display_name"], "New title")
        self.assertIsNone(self.state["session_rename_id"])

    def test_created_link_is_stored_per_session_and_auto_copy_is_requested(self):
        request_patches = self.render_list(
            {"request_share_session_session-1"}
        )
        with self.apply_patches(request_patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        confirm_patches = self.render_list(
            {"confirm_share_session_session-1"}
        )
        with patch.object(
            sidebar,
            "get_server_secret",
            return_value="https://svedos.example",
        ), patch.object(
            sidebar,
            "create_share_token",
            return_value="new-token",
        ) as create_share, self.apply_patches(confirm_patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        create_share.assert_called_once_with("session-1", "owner-1")
        self.assertEqual(
            self.state["session_share_links"]["session-1"],
            "https://svedos.example/?share=new-token",
        )
        self.assertEqual(
            self.state["session_share_copy_request_id"],
            "session-1",
        )

        copy_patches = self.render_list(set())
        with patch.object(
            sidebar.components,
            "html",
        ) as component, self.apply_patches(copy_patches):
            sidebar._render_session_list.__wrapped__()

        self.assertIn("if (shouldCopy) copyLink();", component.call_args.args[0])
        self.assertIsNone(self.state["session_share_copy_request_id"])

    def test_delete_requires_confirmation_before_deleting(self):
        self.state["session_delete_confirmation_id"] = "session-1"
        patches = self.render_list({"confirm_delete_session_session-1"})
        with patch.object(
            sidebar,
            "delete_session",
        ) as delete_session, self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        delete_session.assert_called_once_with("session-1", "owner-1")
        self.assertEqual(self.state["session_id"], "active-session")
        self.assertIsNone(self.state["session_delete_confirmation_id"])

    def test_confirmed_active_session_delete_starts_new_session(self):
        self.state["session_id"] = "session-1"
        self.state["session_delete_confirmation_id"] = "session-1"
        patches = self.render_list({"confirm_delete_session_session-1"})
        with patch.object(sidebar, "delete_session") as delete_session, patch.object(
            sidebar,
            "_start_new_session",
        ) as start_new, self.apply_patches(patches):
            with self.assertRaises(RerunRequested):
                sidebar._render_session_list.__wrapped__()

        delete_session.assert_called_once_with("session-1", "owner-1")
        start_new.assert_called_once()


if __name__ == "__main__":
    unittest.main()
