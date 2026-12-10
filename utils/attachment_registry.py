from copy import deepcopy
from datetime import datetime
from uuid import uuid4

from utils.intent_memory import infer_attachment_roles


ROLE_ALIASES = {
    "master": "track",
    "main": "track",
    "мой трек": "track",
    "основной трек": "track",
    "reference": "reference",
    "референс": "reference",
    "vocal": "vocal",
    "вокал": "vocal",
    "beat": "beat",
    "бит": "beat",
}

_SINGLE_FILE_ROLES = {"track", "reference", "beat", "vocal"}


def normalize_role(role):
    normalized = str(role or "unknown").strip().casefold()
    return ROLE_ALIASES.get(normalized, normalized if normalized in {
        "track",
        "reference",
        "vocal",
        "beat",
        "stem",
        "unknown",
    } else "unknown")


def add_attachment(registry, attachment):
    record = deepcopy(attachment)
    record["role"] = normalize_role(record.get("role"))
    record.setdefault("upload_status", "ожидает сохранения")
    record.setdefault("analysis_status", "не запускался")
    registry.append(record)
    return record


def attachments_for_message(registry, message_index):
    return [
        deepcopy(item)
        for item in registry
        if item.get("message_index") == message_index
    ]


def active_attachment_records(session_state):
    active_ids = session_state.get("active_attachment_ids", [])
    if not isinstance(active_ids, list):
        return []
    registry = session_state.get("attachment_registry", [])
    by_id = {
        item.get("file_id"): item
        for item in registry
        if item.get("file_id")
    }
    return [
        by_id[file_id]
        for file_id in active_ids
        if file_id in by_id
    ]


def resolve_restored_active_attachment_ids(
    saved_active_ids,
    registry,
    selected_object_keys=(),
    recent_attachment_ids=(),
):
    available_ids = {
        item.get("file_id")
        for item in registry
        if item.get("file_id")
    }
    if isinstance(saved_active_ids, list):
        return [
            file_id
            for file_id in saved_active_ids
            if file_id in available_ids
        ]

    active_ids = [
        item["file_id"]
        for item in registry
        if (
            item.get("file_id")
            and item.get("object_key") in selected_object_keys
        )
    ]
    for file_id in recent_attachment_ids:
        if file_id in available_ids and file_id not in active_ids:
            active_ids.append(file_id)
    return active_ids


def restore_attachment_file_ids(file_metadata, chat_history, saved_file_ids=None):
    file_ids_by_object_key = {}
    if isinstance(saved_file_ids, dict):
        file_ids_by_object_key.update(
            {
                object_key: file_id
                for object_key, file_id in saved_file_ids.items()
                if object_key and file_id
            }
        )
    for message in chat_history:
        if not isinstance(message, dict):
            continue
        attachments = message.get("_svedos_attachments", [])
        if not isinstance(attachments, list):
            continue
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            object_key = attachment.get("object_key")
            file_id = attachment.get("file_id")
            if object_key and file_id:
                file_ids_by_object_key.setdefault(object_key, file_id)
    for item in file_metadata:
        object_key = item.get("object_key")
        if object_key:
            item["file_id"] = (
                item.get("file_id")
                or file_ids_by_object_key.get(object_key)
                or object_key
            )
            file_ids_by_object_key.setdefault(
                object_key,
                item["file_id"],
            )
    return file_ids_by_object_key


def activate_attachment(session_state, file_id):
    registry = session_state.setdefault("attachment_registry", [])
    attachment = next(
        (item for item in registry if item.get("file_id") == file_id),
        None,
    )
    if attachment is None:
        raise ValueError("Не удалось найти выбранное вложение.")

    role = normalize_role(attachment.get("role"))
    active_ids = list(session_state.get("active_attachment_ids", []))
    if role in _SINGLE_FILE_ROLES:
        active_ids = [
            active_id
            for active_id in active_ids
            if not any(
                item.get("file_id") == active_id
                and normalize_role(item.get("role")) == role
                for item in registry
            )
        ]
    if file_id not in active_ids:
        active_ids.append(file_id)
    session_state["active_attachment_ids"] = active_ids
    return attachment


def remove_active_attachment(session_state, file_id):
    attachment = next(
        (
            item
            for item in session_state.get("attachment_registry", [])
            if item.get("file_id") == file_id
        ),
        None,
    )
    if attachment is None:
        raise ValueError("Не удалось найти выбранное вложение.")

    session_state["active_attachment_ids"] = [
        active_id
        for active_id in session_state.get("active_attachment_ids", [])
        if active_id != file_id
    ]
    object_key = attachment.get("object_key")
    paths = {
        "track_path": ("file_path", ""),
        "reference_path": ("ref_path", None),
        "beat_path": ("beat_path", None),
        "vocal_path": ("vocal_path", None),
    }
    file_refs = session_state.setdefault("file_refs", {})
    for field, (state_path, empty_value) in paths.items():
        if file_refs.get(field) == object_key:
            file_refs.pop(field, None)
            session_state[state_path] = empty_value
    if session_state.get("analysis_mode") == "stems" and not all(
        session_state.get(field) for field in ("beat_path", "vocal_path")
    ):
        session_state["analysis_mode"] = "master"
    session_state["analyzed"] = session_has_analysis_source(session_state)
    return attachment


def analysis_status_for_attachment(
    attachment,
    profiles,
    algorithm_version,
):
    role = normalize_role(attachment.get("role"))
    if role == "unknown":
        return "Роль не определена — выберите роль"

    file_id = attachment.get("file_id")
    profile = (profiles or {}).get(file_id)
    if not analysis_profile_matches(
        profile,
        file_id,
        role,
        attachment.get("sha256"),
        algorithm_version,
    ):
        return "Ожидает анализа"

    status = profile.get("status")
    if status == "completed":
        return "Анализ завершён"
    if status == "failed":
        reason = str(profile.get("error") or "причина не указана")
        return f"Ошибка анализа: {reason}"
    if status == "analyzing":
        return "Идёт анализ"
    if status == "queued":
        return "В очереди на анализ"
    return "Ожидает анализа"


def analysis_profile_matches(
    profile,
    file_id,
    role,
    sha256,
    algorithm_version,
):
    if (
        not isinstance(profile, dict)
        or profile.get("file_id") != file_id
        or normalize_role(profile.get("role")) != normalize_role(role)
        or profile.get("sha256") != sha256
        or profile.get("algorithm_version") != algorithm_version
    ):
        return False
    if profile.get("status") == "completed":
        return isinstance(profile.get("result"), dict)
    return profile.get("status") == "failed"


def set_attachment_role(session_state, file_id, role):
    role = normalize_role(role)
    registry = session_state.setdefault("attachment_registry", [])
    attachment = next(
        (item for item in registry if item.get("file_id") == file_id),
        None,
    )
    if attachment is None:
        raise ValueError("Не удалось найти выбранное вложение.")

    object_key = attachment.get("object_key")
    old_role = normalize_role(attachment.get("role"))
    paths = {
        "track": ("track_path", "file_path"),
        "reference": ("reference_path", "ref_path"),
        "beat": ("beat_path", "beat_path"),
        "vocal": ("vocal_path", "vocal_path"),
    }
    file_refs = session_state.setdefault("file_refs", {})
    old_path = None
    if old_role in paths:
        old_field, old_state_path = paths[old_role]
        if file_refs.get(old_field) == object_key:
            old_path = session_state.get(old_state_path)
            session_state[old_state_path] = (
                "" if old_state_path == "file_path" else None
            )
            file_refs.pop(old_field, None)
            if (
                old_role in {"beat", "vocal"}
                and file_refs.get("track_path") == object_key
            ):
                file_refs.pop("track_path", None)
                session_state["file_path"] = ""

    local_path = (
        session_state.get("audio_runtime_cache", {}).get(object_key)
        or old_path
    )
    if role in paths:
        field, state_path = paths[role]
        if local_path:
            session_state[state_path] = local_path
        file_refs[field] = object_key
        if role == "track":
            session_state["track_name"] = attachment.get(
                "name",
                session_state.get("track_name", ""),
            )
            session_state["display_name"] = session_state["track_name"]

    attachment["role"] = role
    activate_attachment(session_state, file_id)
    session_state.setdefault("file_roles", {})[object_key] = role
    for metadata in session_state.get("file_metadata", []):
        if metadata.get("object_key") == object_key:
            metadata["role"] = role
            metadata["file_id"] = file_id

    for message in session_state.get("chat_history", []):
        for item in message.get("_svedos_attachments", []):
            if item.get("file_id") == file_id:
                item["role"] = role
    for item in session_state.get("pending_chat_attachments", []):
        if item.get("file_id") == file_id:
            item["role"] = role
    pending = session_state.get("pendingai_payload")
    if isinstance(pending, dict):
        for item in pending.get("attachments_snapshot", []):
            if item.get("file_id") == file_id:
                item["role"] = role
    for message in session_state.get("chat_history", []):
        marker = message.get("_svedos_ai_request")
        if isinstance(marker, dict):
            for item in marker.get("attachments_snapshot", []):
                if item.get("file_id") == file_id:
                    item["role"] = role

    if role == "track":
        session_state["analysis_mode"] = "master"
    elif role in {"beat", "vocal"} and all(
        session_state.get(field) for field in ("beat_path", "vocal_path")
    ):
        session_state["analysis_mode"] = "stems"
    elif session_state.get("analysis_mode") == "stems" and not all(
        session_state.get(field) for field in ("beat_path", "vocal_path")
    ):
        session_state["analysis_mode"] = "master"
    session_state["analyzed"] = session_has_analysis_source(session_state)
    return attachment


def apply_chat_attachments(
    session_state,
    attachments,
    question,
    save_upload,
    report_error,
    report_warning,
):
    if not session_state.get("session_id"):
        session_state["session_id"] = str(uuid4())
        session_state["session_created_at"] = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
    if not session_state.get("track_name"):
        session_state["track_name"] = "Новый диалог"
    if not session_state.get("display_name"):
        session_state["display_name"] = "Новый диалог"
    if not attachments:
        session_state["analyzed"] = session_has_analysis_source(session_state)
        return []

    drafts = list(session_state.get("pending_chat_attachment_drafts", []))
    prior_track_path = session_state.get("file_path")
    prior_track_key = session_state.get("file_refs", {}).get("track_path")
    prior_track_name = session_state.get("track_name")
    prior_display_name = session_state.get("display_name")
    track_candidates = 0
    track_candidate_ids = []
    message_attachments = []
    previous_context = " ".join(
        str(message.get("content") or "")
        for message in session_state.get("chat_history", [])[:-1]
        if message.get("role") == "user"
    )
    roles = infer_attachment_roles(
        [uploaded_file.name for uploaded_file in attachments],
        question,
        previous_context=previous_context,
    )
    for index, uploaded_file in enumerate(attachments):
        file_id = (
            drafts[index].get("file_id")
            if index < len(drafts)
            else uuid4().hex
        )
        role = roles[index]
        prefix = (
            role
            if role in {"reference", "track", "beat", "vocal", "stem"}
            else "track"
        )
        try:
            file_path, object_key = save_upload(
                uploaded_file,
                prefix,
                session_state,
            )
        except (ValueError, RuntimeError, OSError) as error:
            report_error(
                f"Не удалось прикрепить «{uploaded_file.name}»: {error}"
            )
            message_attachments.append(
                {
                    "file_id": file_id,
                    "name": uploaded_file.name,
                    "role": role,
                    "object_key": None,
                    "upload_status": f"ошибка: {error}",
                    "analysis_status": "не запускался",
                }
            )
            continue

        session_state.setdefault("file_roles", {})[object_key] = role
        metadata = next(
            (
                item
                for item in session_state.get("file_metadata", [])
                if item.get("object_key") == object_key
            ),
            None,
        )
        if metadata is not None:
            metadata["file_id"] = file_id
            metadata["role"] = role
            metadata["original_name"] = uploaded_file.name
        attachment_record = {
            "file_id": file_id,
            "name": uploaded_file.name,
            "role": role,
            "object_key": object_key,
            "sha256": metadata.get("sha256") if metadata else None,
            "upload_status": "сохранён",
            "analysis_status": "ожидает анализа",
            "message_index": max(
                0,
                len(session_state.get("chat_history", [])) - 1,
            ),
        }
        existing_record = next(
            (
                item
                for item in session_state.setdefault(
                    "attachment_registry", []
                )
                if item.get("object_key") == object_key
            ),
            None,
        )
        if existing_record is None:
            session_state["attachment_registry"].append(
                attachment_record
            )
        else:
            existing_record.update(attachment_record)
        message_attachments.append(attachment_record)
        if role == "reference":
            session_state["ref_path"] = file_path
            session_state.setdefault("file_refs", {})[
                "reference_path"
            ] = object_key
        elif role == "beat":
            session_state["beat_path"] = file_path
            session_state.setdefault("file_refs", {})["beat_path"] = object_key
            session_state["analysis_mode"] = "stems"
        elif role == "vocal":
            session_state["vocal_path"] = file_path
            session_state.setdefault("file_refs", {})[
                "vocal_path"
            ] = object_key
            session_state["analysis_mode"] = "stems"
        elif role == "track":
            track_candidates += 1
            track_candidate_ids.append(file_id)
            if track_candidates == 1:
                session_state["file_path"] = file_path
                session_state.setdefault("file_refs", {})[
                    "track_path"
                ] = object_key
                session_state["track_name"] = uploaded_file.name
                session_state["display_name"] = uploaded_file.name
                session_state["analysis_mode"] = "master"
            else:
                attachment_record["analysis_status"] = (
                    "основной трек не выбран однозначно"
                )
        if role != "track":
            activate_attachment(session_state, file_id)
    if track_candidates == 1:
        activate_attachment(session_state, track_candidate_ids[0])
    elif track_candidates > 1:
        session_state["file_path"] = prior_track_path
        session_state.setdefault("file_refs", {})[
            "track_path"
        ] = prior_track_key
        session_state["track_name"] = prior_track_name
        session_state["display_name"] = prior_display_name
        session_state["active_attachment_ids"] = [
            active_id
            for active_id in session_state.get("active_attachment_ids", [])
            if active_id not in track_candidate_ids
        ]
        for candidate_id in track_candidate_ids:
            candidate = next(
                item
                for item in session_state["attachment_registry"]
                if item.get("file_id") == candidate_id
            )
            candidate["role"] = "unknown"
            for metadata in session_state.get("file_metadata", []):
                if metadata.get("object_key") == candidate.get("object_key"):
                    metadata["role"] = "unknown"
            for item in message_attachments:
                if item.get("file_id") == candidate_id:
                    item["role"] = "unknown"
            session_state.setdefault("file_roles", {})[
                candidate.get("object_key")
            ] = "unknown"
            activate_attachment(session_state, candidate_id)
        report_warning(
            "В сообщении несколько файлов-кандидатов на основной трек. "
            "Сохранён прежний выбор; укажите точное имя основного файла."
        )
    session_state["pending_chat_attachments"] = deepcopy(message_attachments)
    session_state["analyzed"] = session_has_analysis_source(session_state)
    return message_attachments


def session_has_analysis_source(session_state):
    if any(
        session_state.get(field)
        for field in ("file_path", "ref_path", "beat_path", "vocal_path")
    ):
        return True

    active_ids = session_state.get("active_attachment_ids")
    registry = session_state.get("attachment_registry", [])
    if isinstance(active_ids, list):
        return any(
            item.get("file_id") in active_ids
            and normalize_role(item.get("role"))
            in {"track", "reference", "beat", "vocal", "stem"}
            and item.get("object_key")
            for item in registry
        )
    return any(
        normalize_role(item.get("role"))
        in {"track", "reference", "beat", "vocal", "stem"}
        and item.get("object_key")
        for item in registry
    )


def resolve_analysis_paths(session_state):
    registry = session_state.get("attachment_registry", [])
    available = [
        f"{item.get('role')}: {item.get('name')}"
        for item in registry
        if item.get("object_key")
    ]
    if session_state.get("analysis_mode") == "stems":
        paths = []
        missing_roles = []
        for role, field in (("beat", "beat_path"), ("vocal", "vocal_path")):
            path = session_state.get(field)
            if path:
                paths.append((role, f"{role}_path", path))
            else:
                missing_roles.append(role)
        if missing_roles:
            raise ValueError(
                "Для стем-анализа отсутствуют роли: "
                + ", ".join(missing_roles)
                + ". Доступные файлы: "
                + (", ".join(available) if available else "нет")
            )
        return paths

    track_path = session_state.get("file_path")
    if not track_path:
        raise ValueError(
            "Основной трек (роль track/master) не прикреплён. "
            "Доступные файлы: "
            + (", ".join(available) if available else "нет")
        )
    return [("master", "track_path", track_path)]


def resolve_master(registry):
    track_items = [
        item
        for item in registry
        if normalize_role(item.get("role")) == "track"
        and item.get("object_key")
    ]
    if len(track_items) == 1:
        return track_items[0]
    if not track_items:
        return None
    return None
