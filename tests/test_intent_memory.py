import unittest

from utils.intent_memory import (
    detect_experiment_feedback,
    infer_attachment_roles,
    infer_file_role,
    rebuild_intent_memory,
    update_intent_memory,
)
from utils.attachment_registry import (
    activate_attachment,
    active_attachment_records,
    analysis_profile_matches,
    add_attachment,
    analysis_status_for_attachment,
    apply_chat_attachments,
    attachments_for_message,
    normalize_role,
    remove_active_attachment,
    resolve_analysis_paths,
    resolve_master,
    restore_attachment_file_ids,
    resolve_restored_active_attachment_ids,
    set_attachment_role,
    session_has_analysis_source,
)


class IntentMemoryTests(unittest.TestCase):
    def test_infer_reference_and_track_roles(self):
        self.assertEqual(
            infer_file_role("favorite.wav", "Сделай ближе к этому референсу"),
            "reference",
        )
        self.assertEqual(
            infer_file_role("mix.wav", "Проанализируй мой трек"),
            "track",
        )

    def test_batch_roles_use_explicit_order_and_file_names_without_defaulting(self):
        self.assertEqual(
            infer_attachment_roles(
                ["mix-a.mp3", "mix-b.mp3"],
                "Заливаю мастер и референс",
            ),
            ["track", "reference"],
        )
        self.assertEqual(
            infer_attachment_roles(
                ["vocal_take.wav", "beat.wav"],
                "Это мой вокал и бит",
            ),
            ["vocal", "beat"],
        )
        self.assertEqual(
            infer_attachment_roles(["unknown-a.mp3", "unknown-b.mp3"]),
            ["unknown", "unknown"],
        )
        self.assertEqual(
            infer_attachment_roles(
                ["reference.wav"],
                "Вот референс",
            ),
            ["reference"],
        )

    def test_recent_context_can_resolve_roles_in_attachment_order(self):
        self.assertEqual(
            infer_attachment_roles(
                ["first.wav", "second.wav"],
                "Вот эти файлы",
                previous_context="Загружаю мастер и референс",
            ),
            ["track", "reference"],
        )

    def test_experiment_feedback_is_preserved_compactly(self):
        memory = update_intent_memory(
            {},
            "Я применил EQ, но стало хуже",
        )
        self.assertEqual(memory["experiments"][0]["feedback"], "rejected")
        self.assertEqual(
            detect_experiment_feedback("Совет отменил"),
            "cancelled",
        )

    def test_experiment_feedback_is_rebuilt_from_restored_chat_history(self):
        memory = rebuild_intent_memory(
            [
                {"role": "user", "content": "Звук резкий"},
                {
                    "role": "assistant",
                    "content": "Проверь, поможет ли EQ на вокале.",
                },
                {
                    "role": "user",
                    "content": "Я попробовал, стало хуже",
                },
            ]
        )

        self.assertEqual(memory["last_recommendation"], "Проверь, поможет ли EQ на вокале.")
        self.assertEqual(memory["experiments"][-1]["feedback"], "rejected")

    def test_welcome_message_is_not_treated_as_user_experiment_context(self):
        memory = rebuild_intent_memory(
            [
                {
                    "role": "assistant",
                    "content": "Привет! Я OwnFlow. Помогу разобраться в звуке.",
                    "_svedos_welcome": True,
                }
            ]
        )

        self.assertEqual(memory, {})


class AttachmentRegistryTests(unittest.TestCase):
    class Upload:
        def __init__(self, name):
            self.name = name

    def new_attachment_state(self, session_id):
        return {
            "session_id": session_id,
            "session_created_at": "2026-12-09T00:00:00",
            "track_name": "",
            "display_name": "",
            "file_path": "",
            "ref_path": None,
            "beat_path": None,
            "vocal_path": None,
            "file_refs": {},
            "file_roles": {},
            "file_metadata": [],
            "audio_hash_cache": {},
            "audio_runtime_cache": {},
            "attachment_registry": [],
            "pending_chat_attachments": [],
            "pending_chat_attachment_drafts": [],
            "chat_history": [{"role": "user", "content": "attach"}],
            "analysis_mode": "master",
            "analyzed": False,
        }

    def test_normalize_roles_and_resolve_unique_master(self):
        registry = []
        add_attachment(
            registry,
            {
                "file_id": "1",
                "name": "master.wav",
                "role": "master",
                "object_key": "owner/session/master.wav",
                "message_index": 0,
            },
        )
        add_attachment(
            registry,
            {
                "file_id": "2",
                "name": "reference.wav",
                "role": "референс",
                "object_key": "owner/session/reference.wav",
                "message_index": 0,
            },
        )
        self.assertEqual(normalize_role("master"), "track")
        self.assertEqual(resolve_master(registry)["file_id"], "1")
        self.assertEqual(len(attachments_for_message(registry, 0)), 2)

    def test_duplicate_master_roles_require_explicit_selection(self):
        registry = [
            {"file_id": "1", "role": "track", "object_key": "a"},
            {"file_id": "2", "role": "track", "object_key": "b"},
        ]
        self.assertIsNone(resolve_master(registry))

    def test_duplicate_names_keep_distinct_file_ids(self):
        registry = []
        add_attachment(registry, {
            "file_id": "a",
            "name": "mix.wav",
            "role": "stem",
            "object_key": "1",
            "message_index": 0,
        })
        add_attachment(registry, {
            "file_id": "b",
            "name": "mix.wav",
            "role": "stem",
            "object_key": "2",
            "message_index": 0,
        })
        self.assertEqual(
            [item["file_id"] for item in attachments_for_message(registry, 0)],
            ["a", "b"],
        )

    def test_active_context_replaces_single_role_without_rewriting_history(self):
        history = [
            {
                "role": "user",
                "content": "Загрузил мастер",
                "_svedos_attachments": [{"file_id": "old-master"}],
            }
        ]
        state = {
            "attachment_registry": [
                {
                    "file_id": "old-master",
                    "role": "track",
                    "object_key": "old-master-key",
                },
                {
                    "file_id": "reference",
                    "role": "reference",
                    "object_key": "reference-key",
                },
                {
                    "file_id": "new-master",
                    "role": "track",
                    "object_key": "new-master-key",
                },
            ],
            "active_attachment_ids": ["old-master", "reference"],
            "chat_history": history,
        }

        activate_attachment(state, "new-master")

        self.assertEqual(
            state["active_attachment_ids"],
            ["reference", "new-master"],
        )
        self.assertEqual(
            [item["file_id"] for item in active_attachment_records(state)],
            ["reference", "new-master"],
        )
        self.assertEqual(state["chat_history"], history)
        self.assertIn(
            "old-master-key",
            {item["object_key"] for item in state["attachment_registry"]},
        )

    def test_removing_active_file_preserves_history_and_stored_registry(self):
        original_message = {
            "role": "user",
            "content": "Мой мастер",
            "_svedos_attachments": [{"file_id": "master-id"}],
        }
        state = {
            "attachment_registry": [
                {
                    "file_id": "master-id",
                    "role": "track",
                    "object_key": "master-key",
                }
            ],
            "active_attachment_ids": ["master-id"],
            "file_refs": {"track_path": "master-key"},
            "file_path": "C:\\audio\\master.wav",
            "ref_path": None,
            "beat_path": None,
            "vocal_path": None,
            "chat_history": [original_message],
            "analyzed": True,
        }

        remove_active_attachment(state, "master-id")

        self.assertEqual(state["active_attachment_ids"], [])
        self.assertEqual(state["file_path"], "")
        self.assertEqual(state["file_refs"], {})
        self.assertEqual(state["chat_history"], [original_message])
        self.assertEqual(len(state["attachment_registry"]), 1)
        self.assertFalse(state["analyzed"])

    def test_restore_active_context_uses_saved_ids_and_legacy_path_fallback(self):
        registry = [
            {"file_id": "master-id", "object_key": "master-key"},
            {"file_id": "reference-id", "object_key": "reference-key"},
            {"file_id": "stem-id", "object_key": "stem-key"},
        ]

        self.assertEqual(
            resolve_restored_active_attachment_ids(
                ["reference-id", "missing-id"],
                registry,
                selected_object_keys=["master-key"],
            ),
            ["reference-id"],
        )
        self.assertEqual(
            resolve_restored_active_attachment_ids(
                None,
                registry,
                selected_object_keys=["master-key"],
                recent_attachment_ids=["stem-id"],
            ),
            ["master-id", "stem-id"],
        )

    def test_restored_file_ids_keep_duplicate_names_distinct(self):
        metadata = [
            {"object_key": "owner/session/master.wav", "original_name": "mix.wav"},
            {"object_key": "owner/session/reference.wav", "original_name": "mix.wav"},
        ]
        history = [
            {
                "role": "user",
                "_svedos_attachments": [
                    {
                        "object_key": "owner/session/master.wav",
                        "file_id": "master-uuid",
                    },
                    {
                        "object_key": "owner/session/reference.wav",
                        "file_id": "reference-uuid",
                    },
                ],
            }
        ]

        restore_attachment_file_ids(metadata, history)

        self.assertEqual(
            [item["file_id"] for item in metadata],
            ["master-uuid", "reference-uuid"],
        )

    def test_status_comes_from_matching_analysis_profile(self):
        attachment = {
            "file_id": "file-1",
            "role": "reference",
            "sha256": "digest",
        }
        profiles = {
            "file-1": {
                "file_id": "file-1",
                "role": "reference",
                "sha256": "digest",
                "algorithm_version": "v1",
                "status": "completed",
                "result": {"loudness": -12.0},
            }
        }
        self.assertEqual(
            analysis_status_for_attachment(attachment, profiles, "v1"),
            "Анализ завершён",
        )
        self.assertEqual(
            analysis_status_for_attachment(attachment, profiles, "v2"),
            "Ожидает анализа",
        )
        profiles["file-1"]["status"] = "failed"
        profiles["file-1"]["error"] = "повреждённый файл"
        self.assertIn(
            "повреждённый файл",
            analysis_status_for_attachment(attachment, profiles, "v1"),
        )
        self.assertIn(
            "Роль не определена",
            analysis_status_for_attachment(
                {"file_id": "unresolved", "role": "unknown"},
                profiles,
                "v1",
            ),
        )
        self.assertTrue(
            analysis_profile_matches(
                profiles["file-1"],
                "file-1",
                "reference",
                "digest",
                "v1",
            )
        )
        self.assertFalse(
            analysis_profile_matches(
                profiles["file-1"],
                "other-file",
                "reference",
                "digest",
                "v1",
            )
        )

    def test_user_can_change_attachment_role_and_active_source(self):
        state = self.new_attachment_state("session-5")
        state["audio_runtime_cache"] = {"object-1": "tmp/reference.wav"}
        state["file_metadata"] = [
            {
                "object_key": "object-1",
                "file_id": "file-1",
                "role": "unknown",
                "original_name": "reference.wav",
            }
        ]
        state["attachment_registry"] = [
            {
                "file_id": "file-1",
                "name": "reference.wav",
                "role": "unknown",
                "object_key": "object-1",
                "upload_status": "сохранён",
            }
        ]
        state["chat_history"] = [
            {
                "role": "user",
                "_svedos_attachments": [
                    {"file_id": "file-1", "role": "unknown"}
                ],
            }
        ]

        updated = set_attachment_role(state, "file-1", "reference")

        self.assertEqual(updated["role"], "reference")
        self.assertEqual(state["ref_path"], "tmp/reference.wav")
        self.assertEqual(state["file_refs"]["reference_path"], "object-1")
        self.assertEqual(state["file_metadata"][0]["role"], "reference")
        self.assertEqual(
            state["chat_history"][0]["_svedos_attachments"][0]["role"],
            "reference",
        )
        self.assertTrue(session_has_analysis_source(state))

    def test_analysis_source_is_resolved_from_explicit_active_session_state(self):
        first_session = {"file_path": "track-a.wav", "beat_path": None}
        second_session = {"file_path": "", "beat_path": None, "vocal_path": None}
        self.assertTrue(session_has_analysis_source(first_session))
        self.assertFalse(session_has_analysis_source(second_session))

    def test_missing_master_reports_available_roles_without_stale_session_data(self):
        state_without_master = {
            "session_id": "session-2",
            "analysis_mode": "master",
            "file_path": "",
            "attachment_registry": [
                {
                    "role": "reference",
                    "name": "ref.wav",
                    "object_key": "owner/session-2/ref.wav",
                }
            ],
        }
        with self.assertRaisesRegex(
            ValueError,
            "Основной трек.*reference: ref.wav",
        ):
            resolve_analysis_paths(state_without_master)

    def test_stem_sources_are_resolved_from_active_session_paths(self):
        active = {
            "analysis_mode": "stems",
            "beat_path": "beat-session-2.wav",
            "vocal_path": "vocal-session-2.wav",
        }
        self.assertEqual(
            resolve_analysis_paths(active),
            [
                ("beat", "beat_path", "beat-session-2.wav"),
                ("vocal", "vocal_path", "vocal-session-2.wav"),
            ],
        )

    def test_missing_vocal_role_is_reported_for_stem_analysis(self):
        with self.assertRaisesRegex(ValueError, "отсутствуют роли: vocal"):
            resolve_analysis_paths(
                {
                    "analysis_mode": "stems",
                    "beat_path": "beat.wav",
                    "vocal_path": None,
                    "attachment_registry": [],
                }
            )

    def test_apply_attachments_uses_supplied_session_and_resolves_roles(self):
        state = self.new_attachment_state("session-1")
        saves = []

        def save_upload(uploaded_file, prefix, selected_session):
            saves.append(selected_session["session_id"])
            return (
                f"{selected_session['session_id']}/{uploaded_file.name}",
                f"{selected_session['session_id']}/{prefix}/{uploaded_file.name}",
            )

        result = apply_chat_attachments(
            state,
            [
                self.Upload("master.wav"),
                self.Upload("reference.wav"),
                self.Upload("beat.wav"),
                self.Upload("vocal.wav"),
            ],
            "",
            save_upload,
            lambda _: None,
            lambda _: None,
        )

        self.assertEqual(saves, ["session-1"] * 4)
        self.assertEqual(
            [item["role"] for item in result],
            ["track", "reference", "beat", "vocal"],
        )
        self.assertTrue(state["file_path"].endswith("master.wav"))
        self.assertTrue(state["ref_path"].endswith("reference.wav"))
        self.assertTrue(state["beat_path"].endswith("beat.wav"))
        self.assertTrue(state["vocal_path"].endswith("vocal.wav"))
        self.assertEqual(state["analysis_mode"], "stems")
        self.assertTrue(state["analyzed"])
        self.assertEqual(
            set(state["active_attachment_ids"]),
            {item["file_id"] for item in result},
        )

    def test_explicit_role_order_is_applied_to_generic_filenames(self):
        state = self.new_attachment_state("session-1")
        result = apply_chat_attachments(
            state,
            [self.Upload("mix-a.mp3"), self.Upload("mix-b.mp3")],
            "Заливаю мастер и референс",
            lambda upload, prefix, selected: (
                f"{selected['session_id']}/{upload.name}",
                f"{selected['session_id']}/{prefix}/{upload.name}",
            ),
            lambda _: None,
            lambda _: None,
        )

        self.assertEqual(
            [attachment["role"] for attachment in result],
            ["track", "reference"],
        )
        self.assertEqual(state["file_refs"]["track_path"].split("/")[1], "track")
        self.assertEqual(
            state["file_refs"]["reference_path"].split("/")[1],
            "reference",
        )

    def test_apply_text_only_and_missing_track_do_not_reference_implicit_session(self):
        state = self.new_attachment_state("session-2")
        result = apply_chat_attachments(
            state,
            [],
            "Текстовый вопрос",
            lambda *_: self.fail("no upload expected"),
            lambda _: None,
            lambda _: None,
        )
        self.assertEqual(result, [])
        self.assertFalse(state["analyzed"])
        self.assertEqual(state["session_id"], "session-2")
        with self.assertRaisesRegex(ValueError, "Основной трек"):
            resolve_analysis_paths(state)

    def test_attachment_save_failure_is_visible_and_does_not_drop_the_file(self):
        state = self.new_attachment_state("session-3")
        errors = []

        def fail_upload(*_):
            raise ValueError("invalid audio")

        result = apply_chat_attachments(
            state,
            [self.Upload("mix.wav")],
            "",
            fail_upload,
            errors.append,
            lambda _: None,
        )

        self.assertEqual(len(result), 1)
        self.assertIn("ошибка", result[0]["upload_status"])
        self.assertIn("invalid audio", errors[0])
        self.assertFalse(state["analyzed"])

    def test_multiple_master_candidates_preserve_prior_selection(self):
        state = self.new_attachment_state("session-4")
        state["file_path"] = "previous/master.wav"
        state["file_refs"]["track_path"] = "previous-track-key"
        warnings = []

        result = apply_chat_attachments(
            state,
            [self.Upload("master-a.wav"), self.Upload("master-b.wav")],
            "",
            lambda upload, prefix, selected: (
                f"{selected['session_id']}/{upload.name}",
                f"{selected['session_id']}/{prefix}/{upload.name}",
            ),
            lambda _: None,
            warnings.append,
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(state["file_path"], "previous/master.wav")
        self.assertEqual(
            state["file_refs"]["track_path"],
            "previous-track-key",
        )
        self.assertTrue(warnings)
