import logging
import random
import math
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st
import extra_streamlit_components as stx

from utils.config import (
    AUDIO_FACTS,
    INVALID_AUDIO_TYPE_MESSAGE,
    MAX_UPLOAD_SIZE_BYTES,
    SUPPORTED_AUDIO_EXTENSIONS,
    UPLOAD_TOO_LARGE_MESSAGE,
    OWNFLOW_WELCOME_MESSAGE,
)
from utils.aiutils import (
    AIRequestError,
    format_all_metrics_response,
    get_consolidation_prompt,
    get_strict_prompt,
    history_before_pending_question,
    request_ai_response,
    should_format_metrics_locally,
)
from utils.audioutils import (
    ANALYSIS_ALGORITHM_VERSION,
    analyzestems,
    analyze_audio_file,
    cached_audio_sha256,
    compare_spectra,
    get_genre_reference_delta,
    is_sha256,
    remember_audio_sha256,
)
from utils.dsp_context import (
    build_active_attachment_context,
    build_structured_analysis_metrics,
)
from utils.attachment_registry import (
    activate_attachment,
    active_attachment_records,
    analysis_profile_matches,
    apply_chat_attachments as register_chat_attachments,
    normalize_role,
    remove_active_attachment,
    restore_attachment_file_ids,
    resolve_restored_active_attachment_ids,
    resolve_analysis_paths,
    session_has_analysis_source,
)
from utils.attachment_profiles import (
    analyze_after_initial_session_persist,
    analyze_attachment_profiles,
)
from utils.session_store import (
    allow_ai_request,
    load_shared_session,
    load_session,
    record_ai_usage,
    save_analysis,
    save_session,
)
from utils.guest_identity import (
    COOKIE_MAX_AGE_SECONDS,
    COOKIE_NAME,
    get_guest_cookie_secret,
    sign_guest_id,
    resolve_guest_identity,
)
from utils.config import validate_storage_configuration
from utils.storage import (
    AudioStorageError,
    authorize_session_audio,
    materialize_audio,
    save_audio_upload,
    validate_backend_ready,
)
from utils.timing import record_timing_event, timed, timed_stage
from utils.pending_ai import (
    begin_pending_ai_request,
    complete_pending_ai_request,
    fail_pending_ai_request,
    queue_ai_request as enqueue_ai_request,
    queue_chat_request as enqueue_chat_request,
    restore_pending_ai_request,
    resume_queued_ai_request,
)
from utils.intent_memory import rebuild_intent_memory, update_intent_memory
from utils.onboarding_lifecycle import (
    begin_onboarding_action,
    finish_onboarding_action,
)
from views.chat import ensure_new_session_welcome, render_chat
from views.onboarding import render_onboarding
from views.settings import render_settings
from views.sidebar import render_sidebar


logger = logging.getLogger(__name__)
st.set_page_config(page_title="OwnFlow", layout="wide")

SESSION_DEFAULTS = {
    "analyzed": False,
    "chat_history": [],
    "attachedmetrics": [],
    "old_spectrum": None,
    "old_frequencies": None,
    "segments": [],
    "genre": "Рэп",
    "vibe_description": "",
    "session_vibe_input": None,
    "file_path": "",
    "ref_path": None,
    "beat_path": None,
    "vocal_path": None,
    "analysis_mode": "master",
    "analysis_mode_selector": "master",
    "view_mode": "chat",
    "session_id": None,
    "track_name": "",
    "display_name": "",
    "session_created_at": None,
    "user_id": None,
    "session_save_pending": False,
    "session_save_error": None,
    "pendingai_request": False,
    "pendingai_payload": None,
    "pendingai_error": None,
    "pending_chat_submission": None,
    "onboarding_action": None,
    "chat_upload_generation": 0,
    "session_delete_confirmation_id": None,
    "recovery_mode": False,
    "recovery_token": None,
    "readonly_mode": False,
    "share_token": None,
    "share_link": None,
    "file_refs": {},
    "file_metadata": [],
    "analysis_data": None,
    "context_summary": "",
    "context_summary_message_count": 0,
    "last_ai_metadata": None,
    "audio_runtime_cache": {},
    "audio_hash_cache": {},
    "audio_temp_dir": None,
    "intent_memory": {},
    "file_roles": {},
    "attachment_registry": [],
    "attachment_analysis_profiles": {},
    "active_attachment_ids": [],
    "pending_chat_attachments": [],
    "pending_chat_attachment_drafts": [],
}
_COOKIE_MANAGER_LOADING = {"__svedos_cookie_manager_loading__": True}
for key, default in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = (
            default.copy() if isinstance(default, (list, dict)) else default
        )


@st.cache_resource
def _validate_backend():
    validate_storage_configuration()
    validate_backend_ready()


try:
    _validate_backend()
except RuntimeError as error:
    st.error(str(error))
    st.stop()


@timed("identity_restore")
def _restore_guest_identity():
    try:
        guest_secret = get_guest_cookie_secret()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    cookie_manager = stx.CookieManager(key="svedos_cookie_manager")
    signed_cookie = st.context.cookies.get(COOKIE_NAME)
    component_cookies = cookie_manager.cookie_manager(
        method="getAll",
        key="svedos_guest_identity_probe",
        default=_COOKIE_MANAGER_LOADING,
    )
    component_ready = (
        isinstance(component_cookies, dict)
        and component_cookies != _COOKIE_MANAGER_LOADING
    )
    component_cookie = (
        component_cookies.get(COOKIE_NAME)
        if component_ready
        else None
    )
    guest_id, identity_source = resolve_guest_identity(
        signed_cookie,
        component_cookie,
        component_ready,
        guest_secret,
    )
    if guest_id is None:
        st.info("Восстанавливаем гостевую сессию…")
        st.stop()
    if identity_source == "created":
        cookie_manager.set(
            COOKIE_NAME,
            sign_guest_id(guest_id, guest_secret),
            max_age=COOKIE_MAX_AGE_SECONDS,
            path="/",
            secure=True,
            same_site="lax",
        )
    st.session_state.user_id = guest_id


if not st.session_state.user_id:
    _restore_guest_identity()

st.markdown(
    """
    <style>
        [data-testid="stMain"] {
            overflow: hidden;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1200px;
            margin: 0 auto;
            height: 100dvh;
            min-height: 0;
            box-sizing: border-box;
            overflow: hidden;
            padding-top: 40px;
            padding-bottom: 24px;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
            height: calc(100dvh - 64px);
            min-height: 0;
        }
        [data-testid="stLayoutWrapper"]:has(> [class*="st-key-chat_history_"]) {
            height: min(840px, max(0px, calc(100dvh - 260px))) !important;
            min-height: 0;
            flex: 0 1 auto !important;
        }
        [class*="st-key-chat_history_"] {
            height: 100%;
            min-height: 0;
        }
        [data-testid="stSidebar"] {
            min-width: 260px;
        }
        [data-testid="stSidebarUserContent"] {
            margin-top: -16px;
        }
        [class*="st-key-session_actions_"] [data-testid="stPopoverButton"] {
            justify-content: center;
            padding-left: 0;
            padding-right: 0;
        }
        [class*="st-key-session_actions_"] [data-testid="stPopoverButton"] > div {
            justify-content: center;
        }
        [class*="st-key-session_actions_"] [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] p {
            font-size: 0;
            line-height: 0;
        }
        [class*="st-key-session_actions_"] [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] {
            transform: translateX(-3px);
        }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {
            position: fixed !important;
            left: 1rem !important;
            top: 1rem !important;
            z-index: 1002 !important;
        }
        [data-testid="stMainBlockContainer"] h3 {
            margin-top: 0.2rem;
            margin-bottom: 0.6rem;
            font-size: 1.25rem;
            line-height: 1.35;
        }
        .st-key-ownflow_composer {
            width: 100%;
            max-width: 1200px;
            margin-left: auto;
            margin-right: auto;
        }
        .st-key-ownflow_composer [data-testid="stChatInput"] {
            width: 100%;
            max-width: 100%;
        }
        .st-key-ownflow_composer [data-testid="stHorizontalBlock"] {
            align-items: center;
        }
        [data-testid="stChatMessage"] {
            width: 100%;
            max-width: 1080px;
            margin-left: auto;
            margin-right: auto;
            overflow-wrap: anywhere;
            transform: translateX(-24px);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            max-width: 84ch;
        }
        [class*="st-key-chat_history_"] [data-testid="stVerticalBlockBorderWrapper"] {
            border: 0;
            box-shadow: none;
        }
        @media (max-width: 900px) {
            [data-testid="stMainBlockContainer"] {
                max-width: 100%;
                padding-left: 0.5rem;
                padding-right: 0.5rem;
            }
            [data-testid="stLayoutWrapper"]:has(> [class*="st-key-chat_history_"]) {
                height: min(840px, max(0px, calc(100dvh - 260px))) !important;
            }
            .st-key-ownflow_composer {
                max-width: 100%;
            }
            [data-testid="stChatMessage"] {
                max-width: 100%;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def analysis_segments():
    return tuple(
        (segment["name"], float(segment["start"]), float(segment["end"]))
        for segment in st.session_state.segments
    )


def _json_safe(value):
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _active_attachment_profiles():
    roles_by_file_id = {
        attachment.get("file_id"): normalize_role(attachment.get("role"))
        for attachment in active_attachment_records(st.session_state)
    }
    return {
        file_id: profile
        for file_id, profile in st.session_state.get(
            "attachment_analysis_profiles",
            {},
        ).items()
        if (
            isinstance(profile, dict)
            and file_id in roles_by_file_id
            and roles_by_file_id[file_id] != "unknown"
            and normalize_role(profile.get("role"))
            == roles_by_file_id[file_id]
        )
    }


def _attachment_file_id_map():
    return {
        item["object_key"]: item["file_id"]
        for item in st.session_state.get("file_metadata", [])
        if item.get("object_key") and item.get("file_id")
    }


def _analysis_snapshot(audio_data, stem_data, source_files):
    fields = (
        "absolute_spectrum",
        "analysis_context",
        "request_str",
        "bands_str",
        "dynamics_str",
        "loudness",
        "max_short_term_lufs",
        "rms_dbfs",
        "true_peak_db",
        "max_peak_db",
        "phase_correlation",
        "spectralcentroid",
        "crest_factor",
        "stereo_width_pct",
        "stereo_width_db",
        "plr",
        "short_term_lufs_variance",
        "top_peaks",
        "spectrum",
        "frequencies",
        "segment_analyses",
    )
    snapshot = {
        key: _json_safe(audio_data[key])
        for key in fields
        if key in audio_data
    }
    snapshot["analysis_algorithm_version"] = ANALYSIS_ALGORITHM_VERSION
    snapshot["analysis_mode"] = st.session_state.analysis_mode
    snapshot["analysis_segments"] = _json_safe(analysis_segments())
    snapshot["source_files"] = source_files
    snapshot["attachment_profiles"] = _json_safe(
        st.session_state.get("attachment_analysis_profiles", {})
    )
    snapshot["active_attachment_ids"] = list(
        st.session_state.get("active_attachment_ids", [])
    )
    snapshot["attachment_file_ids"] = _attachment_file_id_map()
    existing_snapshot = (
        st.session_state.get("analysis_data")
        if isinstance(st.session_state.get("analysis_data"), dict)
        else {}
    )
    if isinstance(existing_snapshot.get("previous_master_profile"), dict):
        snapshot["previous_master_profile"] = _json_safe(
            existing_snapshot["previous_master_profile"]
        )
    if stem_data:
        snapshot["stems"] = _json_safe(stem_data)
    return snapshot


def _remember_audio_hash(path, object_key, digest, session_state=None):
    session_state = session_state or st.session_state
    cache_key = object_key or str(Path(path).resolve())
    remember_audio_sha256(
        path,
        session_state.audio_hash_cache,
        cache_key,
        digest,
    )


def _cached_audio_hash(path, object_key, metadata):
    cache_key = object_key or str(Path(path).resolve())
    persisted_digest = metadata.get("sha256")
    digest = cached_audio_sha256(
        path,
        st.session_state.audio_hash_cache,
        cache_key,
        persisted_digest,
    )
    if not is_sha256(persisted_digest):
        metadata["sha256"] = digest
    return digest


def _registered_attachment_sources():
    state = st.session_state
    sources = []
    path_fields = {
        "track": ("track_path", "file_path"),
        "reference": ("reference_path", "ref_path"),
        "beat": ("beat_path", "beat_path"),
        "vocal": ("vocal_path", "vocal_path"),
    }
    for attachment in state.get("attachment_registry", []):
        role = normalize_role(attachment.get("role"))
        object_key = attachment.get("object_key")
        if (
            role not in {"track", "reference", "beat", "vocal", "stem"}
            or not object_key
            or attachment.get("upload_status") != "сохранён"
        ):
            continue

        metadata = next(
            (
                item
                for item in state.get("file_metadata", [])
                if item.get("object_key") == object_key
            ),
            {},
        )
        file_id = (
            attachment.get("file_id")
            or metadata.get("file_id")
            or object_key
        )
        attachment["file_id"] = file_id
        attachment["role"] = role
        metadata["file_id"] = file_id
        metadata["role"] = role
        metadata["original_name"] = (
            metadata.get("original_name")
            or attachment.get("name")
            or "Аудиофайл"
        )
        try:
            path = state.get("audio_runtime_cache", {}).get(object_key)
            if not path or not Path(path).is_file():
                path = None
                if role in path_fields:
                    field, state_path = path_fields[role]
                    if state.get("file_refs", {}).get(field) == object_key:
                        candidate = state.get(state_path)
                        if candidate and Path(candidate).is_file():
                            path = candidate
                if path is None:
                    path = _session_audio_path(
                        state.get("session_id"),
                        "attachment",
                        object_key,
                        state.get("share_token"),
                    )
        except (
            AudioStorageError,
            PermissionError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            attachment["sha256"] = metadata.get("sha256")
            sources.append(
                {
                    "file_id": file_id,
                    "filename": (
                        metadata["original_name"]
                    ),
                    "role": role,
                    "object_key": object_key,
                    "sha256": metadata.get("sha256"),
                    "path": None,
                    "metadata": metadata,
                    "error": str(error),
                }
            )
            continue
        try:
            digest = _cached_audio_hash(path, object_key, metadata)
        except (OSError, ValueError) as error:
            attachment["sha256"] = metadata.get("sha256")
            sources.append(
                {
                    "file_id": file_id,
                    "filename": (
                        metadata.get("original_name")
                        or attachment.get("name")
                        or Path(path).name
                    ),
                    "role": role,
                    "object_key": object_key,
                    "sha256": metadata.get("sha256"),
                    "path": path,
                    "metadata": metadata,
                    "error": str(error),
                }
            )
            continue
        metadata["file_id"] = file_id
        metadata["role"] = role
        metadata["original_name"] = (
            metadata.get("original_name")
            or attachment.get("name")
            or Path(path).name
        )
        attachment["sha256"] = digest
        sources.append(
            {
                "file_id": file_id,
                "filename": metadata["original_name"],
                "role": role,
                "object_key": object_key,
                "sha256": digest,
                "path": path,
                "metadata": metadata,
            }
        )
    return sources


def _persisted_profile_result(source):
    snapshot = st.session_state.get("analysis_data")
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get("analysis_algorithm_version") != ANALYSIS_ALGORITHM_VERSION:
        return None
    role = source["role"]
    expected_segments = (
        []
        if role == "reference"
        else _json_safe(analysis_segments())
    )
    if snapshot.get("analysis_segments") != expected_segments:
        return None
    source_role = {
        "track": "master",
        "beat": "beat",
        "vocal": "vocal",
    }.get(role)
    if not source_role:
        return None
    snapshot_sources = snapshot.get("source_files")
    if not isinstance(snapshot_sources, dict):
        return None
    file_info = snapshot_sources.get(source_role)
    if (
        not isinstance(file_info, dict)
        or file_info.get("sha256") != source.get("sha256")
    ):
        return None
    if role in {"beat", "vocal"}:
        stem_result = snapshot.get("stems", {}).get(role)
        return stem_result if isinstance(stem_result, dict) else None
    excluded = {
        "analysis_algorithm_version",
        "analysis_mode",
        "analysis_segments",
        "source_files",
        "stems",
        "attachment_profiles",
        "active_attachment_ids",
        "attachment_file_ids",
    }
    return {
        key: value
        for key, value in snapshot.items()
        if key not in excluded
    }


def _analyze_registered_attachments(persist_result=True, request_id=None):
    state = st.session_state
    profiles = state.setdefault("attachment_analysis_profiles", {})
    sources = _registered_attachment_sources()
    if request_id:
        logger.info(
            "Chat attachment lifecycle request_id=%s session_id=%s "
            "stage=profile_analysis_started source_count=%s",
            request_id,
            state.get("session_id"),
            len(sources),
        )
    changed = analyze_attachment_profiles(
        sources,
        profiles,
        ANALYSIS_ALGORITHM_VERSION,
        lambda role: (
            []
            if role == "reference"
            else _json_safe(analysis_segments())
        ),
        lambda source, segments: _json_safe(
            analyze_audio_file(
                source["path"],
                segments,
                file_sha256=source["sha256"],
            )
        ),
        lambda source, _: _persisted_profile_result(source),
    )
    if request_id:
        profile_statuses = {}
        for profile in profiles.values():
            if isinstance(profile, dict):
                status = profile.get("status", "unknown")
                profile_statuses[status] = (
                    profile_statuses.get(status, 0) + 1
                )
        logger.info(
            "Chat attachment lifecycle request_id=%s session_id=%s "
            "stage=profile_analysis_completed changed=%s statuses=%s",
            request_id,
            state.get("session_id"),
            changed,
            profile_statuses,
        )
    if not changed:
        return

    existing = state.get("analysis_data")
    snapshot = deepcopy(existing) if isinstance(existing, dict) else {}
    snapshot["attachment_profiles"] = _json_safe(profiles)
    snapshot["active_attachment_ids"] = list(
        state.get("active_attachment_ids", [])
    )
    snapshot["attachment_file_ids"] = _attachment_file_id_map()
    state.analysis_data = snapshot
    if (
        persist_result
        and not state.get("readonly_mode", False)
        and state.get("session_id")
    ):
        try:
            save_analysis(
                state.session_id,
                state.user_id,
                snapshot,
            )
        except (RuntimeError, ValueError, OSError) as error:
            logger.warning(
                "Chat attachment lifecycle request_id=%s session_id=%s "
                "stage=profile_persistence_failed error_type=%s",
                request_id,
                state.get("session_id"),
                type(error).__name__,
            )
            st.error(
                "Профили DSP готовы, но не удалось сохранить их в сессии: "
                f"{error}"
            )
    elif not persist_result:
        logger.info(
            "Chat attachment lifecycle request_id=%s session_id=%s "
            "stage=profile_persistence_deferred reason=session_not_saved",
            request_id,
            state.get("session_id"),
        )


@timed("file_context_and_hash")
def _current_source_files():
    try:
        sources = resolve_analysis_paths(st.session_state)
    except ValueError:
        return {}

    source_files = {}
    for role, field, path in sources:
        if not path or not Path(path).is_file():
            return {}
        object_key = st.session_state.file_refs.get(field)
        metadata = next(
            (
                item
                for item in st.session_state.file_metadata
                if item.get("object_key") == object_key
                and item.get("role") == ("track" if role == "master" else role)
            ),
            {},
        )
        try:
            digest = _cached_audio_hash(path, object_key, metadata)
        except (OSError, ValueError):
            return {}
        source_files[role] = {
            "name": metadata.get("original_name") or Path(path).name,
            "sha256": digest,
            "file_id": metadata.get("file_id") or object_key or digest[:16],
        }
    return source_files


def _snapshot_has_source_files(snapshot, source_files):
    stored_sources = snapshot.get("source_files")
    if not isinstance(stored_sources, dict) or stored_sources.keys() != source_files.keys():
        return False
    return all(
        isinstance(stored_sources.get(role), dict)
        and stored_sources[role].get("sha256") == source.get("sha256")
        for role, source in source_files.items()
    )


def _analysis_matches_current_source(snapshot, source_files):
    return bool(
        isinstance(snapshot, dict)
        and snapshot.get("analysis_algorithm_version")
        == ANALYSIS_ALGORITHM_VERSION
        and snapshot.get("analysis_mode") == st.session_state.analysis_mode
        and snapshot.get("analysis_segments") == _json_safe(analysis_segments())
        and _snapshot_has_source_files(snapshot, source_files)
        and "spectrum" in snapshot
        and "absolute_spectrum" in snapshot
        and "frequencies" in snapshot
        and (
            st.session_state.analysis_mode != "stems"
            or isinstance(snapshot.get("stems"), dict)
        )
    )


def _audio_temp_directory(session_state=None):
    session_state = session_state or st.session_state
    temporary_directory = session_state.get("audio_temp_dir")
    if temporary_directory is None:
        temporary_directory = tempfile.TemporaryDirectory(
            prefix="svedos-audio-"
        )
        session_state.audio_temp_dir = temporary_directory
    return Path(temporary_directory.name)


@timed("audio_upload_and_cache")
def save_versioned_upload(
    uploaded_file,
    prefix,
    session_state=None,
    activate=True,
):
    session_state = session_state or st.session_state
    extension = Path(uploaded_file.name).suffix.lower()
    content_type = str(getattr(uploaded_file, "type", "") or "").lower()
    if (
        extension not in SUPPORTED_AUDIO_EXTENSIONS
        or not content_type.startswith("audio/")
    ):
        raise ValueError(INVALID_AUDIO_TYPE_MESSAGE)
    file_buffer = uploaded_file.getbuffer()
    if file_buffer.nbytes > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(UPLOAD_TOO_LARGE_MESSAGE)

    if not session_state.session_id:
        session_state.session_id = str(uuid4())
        session_state.session_created_at = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
    try:
        object_key, metadata = save_audio_upload(
            session_state.user_id,
            session_state.session_id,
            uploaded_file,
            prefix,
        )
        if not any(
            item.get("object_key") == object_key
            for item in session_state.file_metadata
        ):
            session_state.file_metadata.append(metadata)
        metadata_record = next(
            item
            for item in session_state.file_metadata
            if item.get("object_key") == object_key
        )
        metadata_record["file_id"] = (
            metadata_record.get("file_id") or uuid4().hex
        )
        metadata_record["role"] = normalize_role(prefix)
        metadata_record["original_name"] = Path(uploaded_file.name).name
        registry_record = next(
            (
                item
                for item in session_state.get("attachment_registry", [])
                if item.get("object_key") == object_key
            ),
            None,
        )
        if registry_record is None:
            session_state.setdefault(
                "attachment_registry", []
            ).append(
                {
                    "file_id": metadata_record["file_id"],
                    "name": metadata_record["original_name"],
                    "role": metadata_record["role"],
                    "sha256": metadata_record.get("sha256"),
                    "object_key": object_key,
                    "upload_status": "сохранён",
                    "analysis_status": "ожидает анализа",
                }
            )
        if object_key.startswith(f"{session_state.user_id}/"):
            file_path = _audio_temp_directory(session_state) / (
                f"{uuid4().hex}{extension}"
            )
            with file_path.open("xb") as audio_file:
                audio_file.write(file_buffer)
            session_state.audio_runtime_cache[object_key] = str(file_path)
            _remember_audio_hash(
                file_path,
                object_key,
                metadata_record.get("sha256"),
                session_state,
            )
            if activate:
                activate_attachment(
                    session_state,
                    metadata_record["file_id"],
                )
            return str(file_path), object_key
        _remember_audio_hash(
            object_key,
            object_key,
            metadata_record.get("sha256"),
            session_state,
        )
        if activate:
            activate_attachment(
                session_state,
                metadata_record["file_id"],
            )
        return object_key, object_key
    except (AudioStorageError, OSError) as error:
        st.error(f"Не удалось сохранить аудио: {error}")
        st.stop()


def apply_chat_attachments(session_state, attachments, question):
    return register_chat_attachments(
        session_state,
        attachments,
        question,
        lambda uploaded_file, prefix, state: save_versioned_upload(
            uploaded_file,
            prefix,
            state,
            activate=False,
        ),
        st.error,
        st.warning,
    )


@timed("session_persist")
def persist_current_session():
    if st.session_state.get("readonly_mode", False):
        return False
    if not st.session_state.session_id:
        return False
    if not st.session_state.track_name:
        st.session_state.track_name = "Новый диалог"
    if not st.session_state.display_name:
        st.session_state.display_name = "Новый диалог"
    analysis_data = (
        deepcopy(st.session_state.analysis_data)
        if isinstance(st.session_state.analysis_data, dict)
        else None
    )
    active_attachment_ids = list(
        st.session_state.get("active_attachment_ids", [])
    )
    if analysis_data is not None or active_attachment_ids:
        analysis_data = analysis_data or {}
        analysis_data["active_attachment_ids"] = active_attachment_ids
        analysis_data["attachment_file_ids"] = _attachment_file_id_map()
    session_data = {
        "id": st.session_state.session_id,
        "user_id": st.session_state.user_id,
        "track_name": st.session_state.track_name,
        "display_name": st.session_state.display_name or st.session_state.track_name,
        "genre": st.session_state.genre,
        "vibe_description": st.session_state.vibe_description,
        "created_at": st.session_state.session_created_at,
        "track_path": st.session_state.file_refs.get(
            "track_path",
            st.session_state.file_path,
        ),
        "reference_path": st.session_state.file_refs.get(
            "reference_path",
            st.session_state.ref_path,
        ),
        "analysis_mode": st.session_state.analysis_mode,
        "beat_path": st.session_state.file_refs.get(
            "beat_path",
            st.session_state.beat_path,
        ),
        "vocal_path": st.session_state.file_refs.get(
            "vocal_path",
            st.session_state.vocal_path,
        ),
        "segments": st.session_state.segments,
        "chat_history": st.session_state.chat_history,
        "analysis_data": analysis_data,
        "context_summary": st.session_state.context_summary,
        "context_summary_message_count": (
            st.session_state.context_summary_message_count
        ),
        "file_metadata": st.session_state.file_metadata,
        "old_spectrum": (
            st.session_state.old_spectrum.tolist()
            if st.session_state.old_spectrum is not None
            else None
        ),
        "old_frequencies": (
            st.session_state.old_frequencies.tolist()
            if st.session_state.old_frequencies is not None
            else None
        ),
    }
    try:
        save_session(session_data, owner_id=st.session_state.user_id)
    except (RuntimeError, ValueError, PermissionError, OSError) as error:
        st.session_state.session_save_pending = True
        st.session_state.session_save_error = str(error)
        return False
    st.query_params["sessionid"] = st.session_state.session_id
    st.session_state.session_save_pending = False
    st.session_state.session_save_error = None
    return True


@timed("audio_materialize")
def _session_audio_path(session_id, field, object_key, share_token=None):
    if not object_key:
        return None
    user_id = st.session_state.user_id
    authorize_session_audio(
        session_id,
        object_key,
        user_id=None if share_token else user_id,
        share_token=share_token,
    )
    cached_path = st.session_state.audio_runtime_cache.get(object_key)
    if cached_path and Path(cached_path).is_file():
        path = cached_path
    else:
        path = materialize_audio(
            session_id,
            object_key,
            _audio_temp_directory(),
            user_id=None if share_token else user_id,
            share_token=share_token,
        )
        st.session_state.audio_runtime_cache[object_key] = path
    metadata = next(
        (
            item
            for item in st.session_state.file_metadata
            if item.get("object_key") == object_key
        ),
        {},
    )
    digest = cached_audio_sha256(
        path,
        st.session_state.audio_hash_cache,
        object_key,
        metadata.get("sha256"),
        verify_persisted=True,
    )
    if not is_sha256(metadata.get("sha256")):
        metadata["sha256"] = digest
    return path


def _restore_session(session, readonly=False, share_token=None):
    same_private_session = (
        not readonly
        and not st.session_state.get("readonly_mode", False)
        and st.session_state.get("session_id") == session["id"]
    )
    st.session_state.session_id = session["id"]
    st.session_state.track_name = session["track_name"]
    st.session_state.display_name = session["display_name"]
    st.session_state.session_created_at = session["created_at"]
    st.session_state.genre = session["genre"]
    st.session_state.vibe_description = session["vibe_description"]
    st.session_state.session_vibe_input = session["vibe_description"]
    st.session_state.analysis_mode = session["analysis_mode"]
    st.session_state.analysis_mode_selector = session["analysis_mode"]
    st.session_state.segments = session["segments"]
    st.session_state.file_refs = {
        "track_path": session["track_path"],
        "reference_path": session["reference_path"],
        "beat_path": session["beat_path"],
        "vocal_path": session["vocal_path"],
    }
    st.session_state.file_metadata = session.get("file_metadata", [])
    st.session_state.chat_history = session.get("chat_history", [])
    analysis_data = session.get("analysis_data")
    saved_file_ids = (
        analysis_data.get("attachment_file_ids", {})
        if isinstance(analysis_data, dict)
        else {}
    )
    restore_attachment_file_ids(
        st.session_state.file_metadata,
        st.session_state.chat_history,
        saved_file_ids,
    )
    st.session_state.pending_chat_attachments = []
    st.session_state.pending_chat_attachment_drafts = []
    st.session_state.pending_chat_submission = None
    st.session_state.file_roles = {
        item.get("object_key"): item.get("role")
        for item in session.get("file_metadata", [])
        if item.get("object_key") and item.get("role")
    }
    st.session_state.attachment_registry = [
        {
            "file_id": item.get("file_id") or item.get("object_key"),
            "name": item.get("original_name"),
            "role": item.get("role"),
            "sha256": item.get("sha256"),
            "object_key": item.get("object_key"),
            "upload_status": "сохранён",
            "analysis_status": (
                "анализ завершён"
                if session.get("analysis_data")
                else "ожидает анализа"
            ),
        }
        for item in session.get("file_metadata", [])
    ]
    st.session_state.file_path = _session_audio_path(
        session["id"],
        "track_path",
        session["track_path"],
        share_token,
    )
    st.session_state.ref_path = _session_audio_path(
        session["id"],
        "reference_path",
        session["reference_path"],
        share_token,
    )
    st.session_state.beat_path = _session_audio_path(
        session["id"],
        "beat_path",
        session["beat_path"],
        share_token,
    )
    st.session_state.vocal_path = _session_audio_path(
        session["id"],
        "vocal_path",
        session["vocal_path"],
        share_token,
    )
    metadata_by_key = {
        item.get("object_key"): item
        for item in session.get("file_metadata", [])
        if item.get("object_key")
    }
    for message in st.session_state.chat_history:
        attachments = message.get("_svedos_attachments", [])
        if not isinstance(attachments, list):
            continue
        for attachment in attachments:
            metadata = metadata_by_key.get(attachment.get("object_key"))
            if metadata is None:
                continue
            attachment["file_id"] = (
                metadata.get("file_id")
                or metadata.get("object_key")
            )
            attachment["role"] = metadata.get(
                "role",
                attachment.get("role"),
            )
            attachment["sha256"] = metadata.get("sha256")
    st.session_state.old_spectrum = session["old_spectrum"]
    st.session_state.old_frequencies = session["old_frequencies"]
    st.session_state.analysis_data = analysis_data
    saved_profiles = (
        st.session_state.analysis_data.get("attachment_profiles", {})
        if isinstance(st.session_state.analysis_data, dict)
        else {}
    )
    st.session_state.attachment_analysis_profiles = (
        saved_profiles if isinstance(saved_profiles, dict) else {}
    )
    saved_active_ids = (
        analysis_data.get("active_attachment_ids")
        if isinstance(analysis_data, dict)
        else None
    )
    selected_keys = {
        object_key
        for object_key in (
            session.get("track_path"),
            session.get("reference_path"),
            session.get("beat_path"),
            session.get("vocal_path"),
        )
        if object_key
    }
    latest_attachments = next(
        (
            message.get("_svedos_attachments", [])
            for message in reversed(st.session_state.chat_history)
            if message.get("role") == "user"
            and message.get("_svedos_attachments")
        ),
        [],
    )
    if not isinstance(latest_attachments, list):
        latest_attachments = []
    st.session_state.active_attachment_ids = (
        resolve_restored_active_attachment_ids(
            saved_active_ids,
            st.session_state.attachment_registry,
            selected_keys,
            [
                attachment.get("file_id")
                for attachment in latest_attachments
                if isinstance(attachment, dict)
            ],
        )
    )
    st.session_state.intent_memory = rebuild_intent_memory(
        st.session_state.chat_history
    )
    st.session_state.context_summary = session.get("context_summary", "")
    st.session_state.context_summary_message_count = session.get(
        "context_summary_message_count",
        0,
    )
    st.session_state.readonly_mode = readonly
    st.session_state.share_token = share_token
    st.session_state.recovery_mode = False
    st.session_state.recovery_token = None
    st.session_state.attachedmetrics = []
    st.session_state.analyzed = session_has_analysis_source(
        st.session_state
    )
    if not same_private_session or readonly:
        st.session_state.pendingai_request = False
        st.session_state.pendingai_payload = None
        st.session_state.pendingai_error = None
    st.session_state.view_mode = "chat"
    if not readonly:
        restore_pending_ai_request(
            st.session_state,
            st.session_state.chat_history,
        )


@timed("session_restore")
def restore_session_from_url():
    share_token = st.query_params.get("share")
    session_id = st.query_params.get("sessionid")

    if share_token:
        session = load_shared_session(share_token)
        if session is None:
            st.error(
                "Нет доступа к этой сессии. Возможно, она приватная или "
                "ссылка больше не действует."
            )
            st.stop()
        try:
            _restore_session(session, readonly=True, share_token=share_token)
        except (
            AudioStorageError,
            PermissionError,
            OSError,
            ValueError,
        ) as error:
            st.error(f"Не удалось открыть аудио сессии: {error}")
            st.stop()
        return

    if (
        session_id
        and not st.session_state.get("readonly_mode", False)
        and st.session_state.get("session_id") == session_id
    ):
        restore_pending_ai_request(
            st.session_state,
            st.session_state.chat_history,
        )
        return

    if st.session_state.get("readonly_mode", False):
        from views.sidebar import startnew_session

        startnew_session()

    if session_id:
        session = load_session(session_id, st.session_state.user_id)
        if session is None:
            st.error(
                "Нет доступа к этой сессии. Возможно, она приватная или "
                "ссылка больше не действует."
            )
            st.stop()
        try:
            _restore_session(session)
        except (
            AudioStorageError,
            PermissionError,
            OSError,
            ValueError,
        ) as error:
            st.error(f"Не удалось открыть аудио сессии: {error}")
            st.stop()


@timed("reference_analysis")
def get_reference_data():
    reference_key = st.session_state.file_refs.get("reference_path")
    if not reference_key:
        return None
    attachment = next(
        (
            item
            for item in st.session_state.get("attachment_registry", [])
            if item.get("object_key") == reference_key
            and normalize_role(item.get("role")) == "reference"
        ),
        None,
    )
    if attachment is None:
        return None
    profile = st.session_state.get(
        "attachment_analysis_profiles", {}
    ).get(attachment.get("file_id"))
    if (
        isinstance(profile, dict)
        and profile.get("status") == "completed"
        and profile.get("algorithm_version") == ANALYSIS_ALGORITHM_VERSION
        and profile.get("sha256") == attachment.get("sha256")
        and isinstance(profile.get("result"), dict)
    ):
        return profile["result"]
    return None


def _reference_file_info():
    reference_key = st.session_state.file_refs.get("reference_path")
    if not reference_key:
        return None
    attachment = next(
        (
            item
            for item in st.session_state.get("attachment_registry", [])
            if item.get("object_key") == reference_key
            and normalize_role(item.get("role")) == "reference"
        ),
        None,
    )
    metadata = next(
        (
            item
            for item in st.session_state.get("file_metadata", [])
            if item.get("object_key") == reference_key
        ),
        {},
    )
    if attachment is None:
        return None
    return {
        "name": (
            metadata.get("original_name")
            or attachment.get("name")
            or "Референс"
        ),
        "file_id": attachment.get("file_id"),
        "sha256": metadata.get("sha256") or attachment.get("sha256", ""),
        "role": "reference",
    }


@timed("reference_comparison")
def get_reference_delta(current_audio, reference_data=None):
    if st.session_state.analysis_mode == "stems":
        return (
            "Референс не сравнивается со стемами: это разные типы материала. "
            "Сравни отдельно, прослушивая итоговый микс."
        )
    reference_info = _reference_file_info()
    if reference_info is None:
        return "Референс не прикреплён; сравнение не выполнялось."
    profile = st.session_state.get(
        "attachment_analysis_profiles", {}
    ).get(reference_info["file_id"])
    if not analysis_profile_matches(
        profile,
        reference_info["file_id"],
        "reference",
        reference_info.get("sha256"),
        ANALYSIS_ALGORITHM_VERSION,
    ):
        status = (
            profile.get("error")
            if isinstance(profile, dict)
            and profile.get("status") == "failed"
            else "анализ ещё не завершён"
        )
        return (
            f"Референс «{reference_info['name']}» не сравнивался: "
            f"его DSP-профиль недоступен ({status})."
        )
    if not isinstance(current_audio, dict):
        return (
            "Референс проанализирован отдельно, но сравнение не выполнено: "
            "DSP-профиль основного трека отсутствует."
        )
    current_source = _current_source_files().get("master")
    current_profile = (
        st.session_state.get("attachment_analysis_profiles", {}).get(
            current_source.get("file_id")
        )
        if current_source
        else None
    )
    if not analysis_profile_matches(
        current_profile,
        current_source.get("file_id") if current_source else None,
        "track",
        current_source.get("sha256") if current_source else None,
        ANALYSIS_ALGORITHM_VERSION,
    ):
        return (
            "Референс проанализирован отдельно, но сравнение не выполнено: "
            "DSP-профиль основного трека не завершён."
        )
    reference_data = reference_data or get_reference_data()
    if not isinstance(reference_data, dict):
        return (
            f"Референс «{reference_info['name']}» не сравнивался: "
            "результат анализа недоступен."
        )
    comparison = compare_spectra(current_audio, reference_data)
    reference_label = (
        f"Отдельный референс «{reference_info['name']}» "
        "(не текущий анализируемый материал). "
    )
    if st.session_state.segments:
        return (
            reference_label
            + "Референс проанализирован целиком, а текущий трек — только по "
            "выбранным фрагментам. "
            + comparison
        )
    return reference_label + comparison


@timed("dsp_analysis_or_cache")
def analyze_current_source(source_files=None):
    if source_files is None:
        source_files = _current_source_files()
    if not source_files:
        return None, None
    snapshot = st.session_state.analysis_data
    if _analysis_matches_current_source(snapshot, source_files):
        record_timing_event("dsp_cache", "hit")
        audio_data = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "analysis_algorithm_version",
                "analysis_mode",
                "analysis_segments",
                "source_files",
                "stems",
                "attachment_profiles",
            }
        }
        return audio_data, snapshot.get("stems")

    record_timing_event("dsp_cache", "miss")
    segments = analysis_segments()
    if st.session_state.analysis_mode == "stems":
        beat_path = st.session_state.beat_path
        vocal_path = st.session_state.vocal_path
        if not beat_path or not vocal_path:
            return None, None
        if not Path(beat_path).is_file() or not Path(vocal_path).is_file():
            raise ValueError("Не найден файл бита или вокала этой сессии.")

        stems = analyzestems(
            beat_path,
            vocal_path,
            segments,
            file_sha256=source_files,
        )
        beat_data = stems["beat"]
        vocal_data = stems["vocal"]
        segment_analyses = [
            {
                "name": beat_segment["name"],
                "start": beat_segment["start"],
                "end": beat_segment["end"],
                "beat": beat_segment,
                "vocal": vocal_segment,
            }
            for beat_segment, vocal_segment in zip(
                beat_data["segment_analyses"],
                vocal_data["segment_analyses"],
            )
        ]
        combined_data = {
            **beat_data,
            "segment_analyses": segment_analyses,
            "request_str": (
                "Бит:\n"
                f"{beat_data['request_str']}\n"
                "Вокал:\n"
                f"{vocal_data['request_str']}"
            ),
            "bands_str": (
                "Бит:\n"
                f"{beat_data['bands_str']}\n"
                "Вокал:\n"
                f"{vocal_data['bands_str']}"
            ),
            "dynamics_str": (
                "Метрики бита:\n"
                f"{beat_data['dynamics_str']}\n"
                "Метрики вокала:\n"
                f"{vocal_data['dynamics_str']}"
            ),
            "analysis_context": (
                f"{stems['analysis_context']} "
                f"Бит: {beat_data['analysis_context']} "
                f"Вокал: {vocal_data['analysis_context']}"
            ),
        }
        return combined_data, stems

    track_path = st.session_state.file_path
    if not track_path or not Path(track_path).is_file():
        return None, None
    return (
        analyze_audio_file(
            track_path,
            segments,
            file_sha256=source_files["master"]["sha256"],
        ),
        None,
    )


def request_analysis(
    question,
    audio_data,
    chat_history=None,
    reference_delta="",
    stem_data=None,
    new_version=False,
    source_files=None,
    request_id=None,
    session_id=None,
    request_attempt=1,
    attached_metrics_snapshot=None,
    reference_data=None,
    reference_file=None,
    attachment_profiles=None,
):
    if source_files is None:
        source_files = _current_source_files()
    analysis_mode = st.session_state.analysis_mode
    analysis_context = (
        audio_data.get("analysis_context", "")
        if isinstance(audio_data, dict)
        else "Основной трек не прикреплён; используй только завершённые "
        "DSP-профили вложений."
    )
    if new_version:
        analysis_context = (
            "Я только что загрузил НОВУЮ версию трека после правок. "
            "Используй единственный структурированный блок ниже как "
            "источник актуальных измерений. Не подменяй их предыдущими "
            "значениями из истории и не "
            "повторяй старые советы без подтверждения новыми данными.\n"
            + analysis_context
        )
    stem_context = None
    if stem_data is not None:
        stem_context = (
            f"{stem_data['analysis_context']}\n"
            f"{stem_data['conflict_str']}"
        )
    with timed_stage("llm_prompt_prepare"):
        structured_metrics = build_structured_analysis_metrics(
            audio_data,
            stem_data,
            source_files,
            analysis_mode,
            ANALYSIS_ALGORITHM_VERSION,
            reference_data=reference_data,
            reference_file=reference_file,
            attachment_profiles=attachment_profiles,
        )
        context_diagnostics = {}
        system_prompt, user_prompt = get_strict_prompt(
            question=question,
            genre_name=st.session_state.genre,
            analysis_context=analysis_context,
            reference_delta=reference_delta,
            analysis_mode=analysis_mode,
            stem_data=stem_context,
            genre_delta=(
                get_genre_reference_delta(
                    audio_data,
                    st.session_state.genre,
                )
                if isinstance(audio_data, dict)
                else ""
            ),
            vibe_description=st.session_state.vibe_description,
            structured_metrics=structured_metrics,
            attached_metrics_snapshot=attached_metrics_snapshot,
            has_prior_assistant=any(
                message.get("role") == "assistant"
                for message in (chat_history or [])
            ),
            context_diagnostics=context_diagnostics,
            intent_memory=st.session_state.intent_memory,
        )
    context_categories = ["current_file", "dsp_metrics"]
    if stem_data:
        context_categories.append("stems")
    if audio_data.get("segment_analyses"):
        context_categories.append("segments")
    if any(
        profile.get("role") == "reference"
        for profile in structured_metrics.get("profiles", [])
        if isinstance(profile, dict)
    ):
        context_categories.append("reference")
    if (
        isinstance(attached_metrics_snapshot, dict)
        and attached_metrics_snapshot.get("selected_metrics")
    ):
        context_categories.append("attached_metrics")
    return _request_ai_with_diagnostics(
        system_prompt,
        user_prompt,
        chat_history,
        context_categories,
        request_id,
        session_id,
        request_attempt,
        context_diagnostics,
    )


def _request_ai_with_diagnostics(
    system_prompt,
    user_prompt,
    chat_history=None,
    context_categories=None,
    request_id=None,
    session_id=None,
    request_attempt=1,
    context_diagnostics=None,
):
    metadata = st.session_state.get("last_ai_metadata") or {}

    def persist_diagnostics():
        if (
            not st.session_state.session_id
            or not metadata
            or not metadata.get("model")
        ):
            return
        try:
            with timed_stage("ai_usage_persistence"):
                record_ai_usage(
                    st.session_state.user_id,
                    st.session_state.session_id,
                    metadata.get("model"),
                    metadata.get("prompt_tokens"),
                    metadata.get("completion_tokens"),
                    metadata.get("latency_ms", 0),
                    metadata.get("attempts", 1),
                )
        except RuntimeError as error:
            st.warning(
                "Ответ получен, но диагностические данные AI не сохранены: "
                f"{error}"
            )

    try:
        answer = request_ai_response(
            system_prompt,
            user_prompt,
            chat_history,
            context_categories=context_categories,
            request_id=request_id,
            session_id=session_id,
            request_attempt=request_attempt,
            context_diagnostics=context_diagnostics,
        )
    except AIRequestError:
        metadata = st.session_state.get("last_ai_metadata") or {}
        persist_diagnostics()
        raise
    metadata = st.session_state.get("last_ai_metadata") or {}
    persist_diagnostics()
    return answer


def process_pending_ai_request(payload):
    if st.session_state.get("readonly_mode", False):
        raise ValueError("Опубликованная сессия доступна только для просмотра.")
    request_id = payload.get("request_id")
    session_id = payload.get("session_id") or st.session_state.session_id
    request_attempt = payload.get("attempt", 1)
    logger.info(
        "AI request lifecycle request_id=%s session_id=%s attempt=%s "
        "state=processing stage=handler_started kind=%s",
        request_id,
        session_id,
        request_attempt,
        payload.get("kind"),
    )
    if payload["kind"] == "consolidation":
        system_prompt, user_prompt = get_consolidation_prompt(
            st.session_state.genre,
            payload.get("question", ""),
        )
        st.markdown(f"💡 **Факт о звуке:** {random.choice(AUDIO_FACTS)}")
        return _request_ai_with_diagnostics(
            system_prompt,
            user_prompt,
            st.session_state.chat_history,
            ["dialog_history"],
            request_id,
            session_id,
            request_attempt,
        )

    track_available = bool(
        st.session_state.file_path
        and Path(st.session_state.file_path).is_file()
    )
    active_profiles = _active_attachment_profiles()
    has_attachment_profile = any(
        isinstance(profile, dict)
        and profile.get("status") in {"completed", "failed"}
        for profile in active_profiles.values()
    )
    if not track_available and not has_attachment_profile:
        st.session_state.intent_memory = update_intent_memory(
            st.session_state.intent_memory,
            payload["question"],
        )
        system_prompt, user_prompt = get_strict_prompt(
            question=payload["question"],
            genre_name=st.session_state.genre,
            analysis_context=(
                "Аудиофайл и измерения пока не переданы. Если пользователь "
                "описывает неопределённую проблему, опирайся на историю и "
                "предложи одно конкретное наблюдение при обычном прослушивании: "
                "есть ли момент, который сам привлекает внимание или хочется "
                "переслушать. Не выдумывай причину, не задавай абстрактный "
                "вопрос про общее ощущение, не назначай обработку и не требуй "
                "файл как условие продолжения. Если пользователь уже сообщил "
                "наблюдение, продолжи именно его. Если он не смог ответить на "
                "предыдущий вопрос, не повторяй его и не предлагай фильтр, EQ, "
                "solo/mute или A/B. Не перечисляй инструменты даже как "
                "примеры; ответ «пока не знаю» допустим."
            ),
            analysis_mode="master",
            vibe_description=st.session_state.vibe_description,
            structured_metrics={
                "analysis_algorithm_version": ANALYSIS_ALGORITHM_VERSION,
                "analysis_mode": "chat",
                "metric_units": {},
                "sources": {},
            },
            has_prior_assistant=any(
                message.get("role") == "assistant"
                for message in st.session_state.chat_history
            ),
            intent_memory=st.session_state.intent_memory,
        )
        answer = _request_ai_with_diagnostics(
            system_prompt,
            user_prompt,
            history_before_pending_question(
                st.session_state.chat_history,
                payload["question"],
            ),
            ["chat_intent", "dialog_history"],
            request_id,
            session_id,
            request_attempt,
        )
        st.session_state.intent_memory = update_intent_memory(
            st.session_state.intent_memory,
            payload["question"],
            answer,
        )
        return answer

    logger.info(
        "AI request lifecycle request_id=%s session_id=%s attempt=%s "
        "state=processing stage=dsp_lookup_started",
        request_id,
        session_id,
        request_attempt,
    )
    st.caption("Слушаю ваш трек...")
    previous_track_path = payload.get("previous_track_path")
    if previous_track_path:
        previous_audio = analyze_audio_file(
            previous_track_path,
            analysis_segments(),
        )
        st.session_state.old_spectrum = previous_audio["spectrum"]
        st.session_state.old_frequencies = previous_audio["frequencies"]
        persist_current_session()

    st.caption("Использую результаты анализа текущего материала...")
    source_files = _current_source_files()
    audio_data, stem_data = analyze_current_source(source_files)
    if (
        payload.get("new_version")
        and previous_track_path
        and isinstance(previous_audio, dict)
        and isinstance(audio_data, dict)
    ):
        previous_sha = cached_audio_sha256(previous_track_path)
        current_master = source_files.get("master") if isinstance(source_files, dict) else None
        current_sha = (
            current_master.get("sha256")
            if isinstance(current_master, dict)
            else None
        )
        if previous_sha and current_sha and previous_sha != current_sha:
            existing_data = (
                deepcopy(st.session_state.get("analysis_data"))
                if isinstance(st.session_state.get("analysis_data"), dict)
                else {}
            )
            existing_data["previous_master_profile"] = _json_safe({
                "explicit_version": True,
                "previous_sha256": previous_sha,
                "current_sha256": current_sha,
                "frequencies": previous_audio.get("frequencies"),
                "spectrum": previous_audio.get("spectrum"),
            })
            st.session_state.analysis_data = existing_data
    reference_data = get_reference_data()
    reference_file = _reference_file_info()
    logger.info(
        "AI request lifecycle request_id=%s session_id=%s attempt=%s "
        "state=processing stage=dsp_lookup_complete analysis_mode=%s "
        "source_roles=%s",
        request_id,
        session_id,
        request_attempt,
        st.session_state.analysis_mode,
        sorted(source_files),
    )
    if should_format_metrics_locally(payload["question"]):
        report = format_all_metrics_response(
            build_structured_analysis_metrics(
                audio_data,
                stem_data,
                source_files,
                st.session_state.analysis_mode,
                ANALYSIS_ALGORITHM_VERSION,
                reference_data=reference_data,
                reference_file=reference_file,
                attachment_profiles=active_profiles,
            ),
            payload["question"],
        )
        logger.info(
            "AI request lifecycle request_id=%s session_id=%s attempt=%s "
            "state=completed stage=local_dsp_report source_roles=%s",
            request_id,
            session_id,
            request_attempt,
            sorted(source_files),
        )
        return report
    if payload.get("new_version") and previous_track_path:
        previous_peaks = previous_audio.get("top_peaks", [])
        current_peaks = audio_data.get("top_peaks", [])
        if previous_peaks and current_peaks:
            comparison_message = (
                "📊 Сравнение версий: Главный пик сместился с "
                f"{previous_peaks[0][0]:.0f} Гц на "
                f"{current_peaks[0][0]:.0f} Гц. Это значит, что тональный "
                "баланс в области этого пика изменился; сравни версии на "
                "одинаковой громкости и проверь, поддерживает ли новое "
                "звучание твой замысел."
            )
            st.session_state.chat_history.insert(
                len(st.session_state.chat_history) - 1,
                {"role": "system", "content": comparison_message},
            )
            persist_current_session()
    reference_delta = get_reference_delta(audio_data, reference_data)
    st.markdown(f"💡 **Факт о звуке:** {random.choice(AUDIO_FACTS)}")
    st.caption("ИИ анализирует трек...")
    history_for_model = history_before_pending_question(
        st.session_state.chat_history,
        payload["question"],
    )
    st.session_state.intent_memory = update_intent_memory(
        st.session_state.intent_memory,
        payload["question"],
    )
    answer = request_analysis(
        payload["question"],
        audio_data,
        history_for_model,
        reference_delta,
        stem_data,
        payload.get("new_version", False),
        source_files,
        request_id,
        session_id,
        request_attempt,
        payload.get("attached_metrics_snapshot"),
        reference_data,
        reference_file,
        active_profiles,
    )
    st.session_state.intent_memory = update_intent_memory(
        st.session_state.intent_memory,
        payload["question"],
        answer,
    )
    return answer


@timed("chat_submit_queue")
def queue_ai_request(
    question,
    kind,
    previous_track_path=None,
    new_version=False,
    dsp_context=None,
    attachments_snapshot=None,
    request_id=None,
    existing_message_id=None,
):
    if kind == "chat":
        return enqueue_chat_request(
            st.session_state,
            question,
            persist_current_session,
            allow_ai_request,
            st.session_state.user_id,
            st.context.ip_address,
            dsp_context,
            attachments_snapshot,
            request_id,
            existing_message_id,
        )
    return enqueue_ai_request(
        st.session_state,
        question,
        kind,
        persist_current_session,
        allow_ai_request,
        st.session_state.user_id,
        st.context.ip_address,
        previous_track_path,
        new_version,
    )


def queue_chat_result(chat_result, dsp_context=None):
    session_state = st.session_state
    request_id = chat_result["request_id"]
    question = chat_result["question"]
    pending_payload = session_state.get("pendingai_payload")
    if (
        isinstance(pending_payload, dict)
        and pending_payload.get("request_id") == request_id
    ):
        return pending_payload.get("error_category") != "session_persist_failed"
    session_already_persisted = bool(session_state.get("session_id"))
    draft = next(
        (
            message
            for message in reversed(session_state.chat_history)
            if isinstance(message.get("_svedos_ai_request"), dict)
            and message["_svedos_ai_request"].get("id") == request_id
        ),
        None,
    )
    if draft is None:
        raise RuntimeError("Отправленное сообщение не найдено в истории чата.")
    draft_session_id = draft["_svedos_ai_request"].get("session_id")
    if draft_session_id and draft_session_id != session_state.session_id:
        raise RuntimeError(
            "Сообщение относится к другой сессии; вложения не обработаны."
        )

    uploaded_files = chat_result.get("attachments", [])
    logger.info(
        "Chat attachment lifecycle request_id=%s session_id=%s "
        "stage=attachment_registration_started file_count=%s",
        request_id,
        session_state.get("session_id"),
        len(uploaded_files),
    )
    session_state.pending_chat_attachment_drafts = chat_result.get(
        "attachments_snapshot",
        [],
    )
    attachments_snapshot = apply_chat_attachments(
        session_state,
        uploaded_files,
        question,
    )
    draft["_svedos_attachments"] = deepcopy(attachments_snapshot)
    draft["_svedos_ai_request"]["session_id"] = session_state.session_id
    logger.info(
        "Chat attachment lifecycle request_id=%s session_id=%s "
        "stage=attachment_registration_completed registered_count=%s "
        "active_count=%s",
        request_id,
        session_state.get("session_id"),
        len(attachments_snapshot),
        len(session_state.get("active_attachment_ids", [])),
    )

    request_dsp_context = dsp_context
    if uploaded_files:
        session_ready_for_profile_persistence = (
            analyze_after_initial_session_persist(
                session_already_persisted,
                persist_current_session,
                lambda persist_result: _analyze_registered_attachments(
                    persist_result=persist_result,
                    request_id=request_id,
                ),
            )
        )
        logger.info(
            "Chat attachment lifecycle request_id=%s session_id=%s "
            "stage=initial_session_persisted saved=%s",
            request_id,
            session_state.session_id,
            session_ready_for_profile_persistence,
        )
        active_profiles = _active_attachment_profiles()
        if active_profiles:
            request_dsp_context = build_active_attachment_context(
                active_profiles,
                session_state.analysis_mode,
                ANALYSIS_ALGORITHM_VERSION,
                base_context=dsp_context,
                registered_attachment_ids={
                    item.get("file_id")
                    for item in session_state.get("attachment_registry", [])
                    if item.get("file_id")
                },
            )

    logger.info(
        "Chat attachment lifecycle request_id=%s session_id=%s "
        "stage=AI_request_queue_started",
        request_id,
        session_state.get("session_id"),
    )
    queued = queue_ai_request(
        question,
        "chat",
        dsp_context=request_dsp_context,
        attachments_snapshot=attachments_snapshot,
        request_id=request_id,
        existing_message_id=request_id,
    )
    logger.info(
        "Chat attachment lifecycle request_id=%s session_id=%s "
        "stage=AI_request_queue_completed queued=%s error_category=%s",
        request_id,
        session_state.get("session_id"),
        queued,
        (
            session_state.get("pendingai_payload", {}).get("error_category")
            if isinstance(session_state.get("pendingai_payload"), dict)
            else None
        ),
    )
    session_state.pending_chat_attachments = []
    session_state.pending_chat_attachment_drafts = []
    pending_submission = session_state.get("pending_chat_submission")
    if (
        isinstance(pending_submission, dict)
        and pending_submission.get("request_id") == request_id
    ):
        if queued:
            session_state.pending_chat_submission = None
        else:
            pending_submission["status"] = "failed"
    if not queued:
        draft["_svedos_ai_request"]["status"] = "failed"
        draft["_svedos_ai_request"]["error"] = (
            session_state.get("pendingai_error") or "Запрос не поставлен в очередь."
        )
        persist_current_session()
    return queued


def _process_staged_onboarding_action():
    action = st.session_state.get("onboarding_action")
    if not isinstance(action, dict):
        return False
    result = action.get("result")
    if not isinstance(result, dict):
        return False

    action_id = action["id"]
    session_id = action["session_id"]
    action["status"] = "processing"
    if not action.get("initialized"):
        st.session_state.session_id = session_id
        st.session_state.session_created_at = (
            datetime.now().astimezone().isoformat(timespec="seconds")
        )
        st.session_state.attachedmetrics = []
        st.session_state.genre = result["genre"]
        st.session_state.vibe_description = result.get("vibe_description", "")
        st.session_state.session_vibe_input = st.session_state.vibe_description
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": OWNFLOW_WELCOME_MESSAGE,
                "_svedos_welcome": True,
            }
        ]
        st.session_state.old_spectrum = None
        st.session_state.old_frequencies = None
        st.session_state.analysis_data = None
        st.session_state.file_refs = {}
        st.session_state.file_metadata = []
        st.session_state.analysis_mode = result.get(
            "analysis_mode",
            st.session_state.get("onboarding_analysis_mode", "master"),
        )
        st.session_state.analyzed = True
        st.session_state.view_mode = "chat"
        if st.session_state.analysis_mode == "master":
            track = result["track"]
            st.session_state.track_name = track.name
            st.session_state.display_name = track.name
            st.session_state.beat_path = None
            st.session_state.vocal_path = None
            st.session_state.ref_path = None
            action["question"] = (
                "Дай мне 3 конкретных совета по сведению этого трека."
            )
        else:
            beat = result["beat"]
            vocal = result["vocal"]
            st.session_state.track_name = f"{beat.name} + {vocal.name}"
            st.session_state.display_name = st.session_state.track_name
            st.session_state.file_path = ""
            st.session_state.ref_path = None
            action["question"] = (
                "Проанализируй стемы бита и вокала, найди возможные конфликты "
                "и дай конкретные советы, как освободить место для голоса."
            )
        if st.session_state.vibe_description:
            action["question"] += (
                f"\nМои мысли о треке: {st.session_state.vibe_description}"
            )
        action["initialized"] = True
        logger.info(
            "Onboarding lifecycle event=session_created action_id=%s "
            "session_id=%s",
            action_id,
            session_id,
        )
        logger.info(
            "Onboarding lifecycle event=session_activated action_id=%s "
            "session_id=%s",
            action_id,
            session_id,
        )

    question = action["question"]
    if not action.get("preview_rendered"):
        logger.info(
            "Onboarding lifecycle event=chatnavigationrequested "
            "action_id=%s session_id=%s",
            action_id,
            session_id,
        )
        st.subheader(f"💬 ИИ-Наставник (Жанр: {st.session_state.genre})")
        with st.chat_message("user"):
            st.write(question)
        st.info("Открываю чат и сохраняю аудио для анализа…")
        action["preview_rendered"] = True
        logger.info(
            "Onboarding lifecycle event=chat_rendered action_id=%s "
            "session_id=%s stage=upload_pending",
            action_id,
            session_id,
        )

    if st.session_state.analysis_mode == "master":
        track = result["track"]
        if not st.session_state.file_refs.get("track_path"):
            (
                st.session_state.file_path,
                st.session_state.file_refs["track_path"],
            ) = save_versioned_upload(track, "track")
        reference = result.get("reference")
        if reference is not None and not st.session_state.file_refs.get(
            "reference_path"
        ):
            (
                st.session_state.ref_path,
                st.session_state.file_refs["reference_path"],
            ) = save_versioned_upload(reference, "reference")
        elif reference is None:
            st.session_state.ref_path = None
    else:
        beat = result["beat"]
        vocal = result["vocal"]
        if not st.session_state.file_refs.get("beat_path"):
            (
                st.session_state.beat_path,
                st.session_state.file_refs["beat_path"],
            ) = save_versioned_upload(beat, "beat")
        if not st.session_state.file_refs.get("vocal_path"):
            (
                st.session_state.vocal_path,
                st.session_state.file_refs["vocal_path"],
            ) = save_versioned_upload(vocal, "vocal")
        st.session_state.file_path = st.session_state.beat_path
        st.session_state.file_refs["track_path"] = (
            st.session_state.file_refs["beat_path"]
        )

    pending = st.session_state.get("pendingai_payload")
    already_queued = (
        isinstance(pending, dict)
        and pending.get("session_id") == session_id
    )
    queued = already_queued or queue_ai_request(question, "initial")
    finish_onboarding_action(st.session_state, action_id, queued)
    if queued:
        action["result"] = None
        logger.info(
            "Onboarding lifecycle event=chat_rendered action_id=%s "
            "session_id=%s stage=generation_pending",
            action_id,
            session_id,
        )
    else:
        logger.error(
            "Onboarding lifecycle event=onboarding_failed action_id=%s "
            "session_id=%s error_category=%s",
            action_id,
            session_id,
            (
                st.session_state.pendingai_payload.get("error_category")
                if isinstance(st.session_state.get("pendingai_payload"), dict)
                else "queue_rejected"
            ),
        )
    return queued


if (
    st.session_state.get("session_save_pending", False)
    and not st.session_state.get("analyzed", False)
):
    st.error(
        "Сессия или метаданные аудио ещё не сохранены. "
        "Проверьте доступность хранилища и повторите попытку. "
        "Не закрывайте вкладку до успешного сохранения."
        + (
            f"\n\n{st.session_state.session_save_error}"
            if st.session_state.get("session_save_error")
            else ""
        )
    )
    if st.button("Повторить сохранение", type="primary"):
        if persist_current_session():
            st.rerun()
    st.stop()
elif st.session_state.get("session_save_pending", False):
    st.error(
        "Сессия ещё не сохранена. Запрос не будет отправлен, пока "
        "сохранение не завершится."
        + (
            f"\n\n{st.session_state.get('session_save_error')}"
            if st.session_state.get("session_save_error")
            else ""
        )
    )
    if st.button(
        "Повторить сохранение и продолжить",
        key="retry_active_session_save",
        type="primary",
    ):
        if persist_current_session():
            resume_queued_ai_request(
                st.session_state,
                st.session_state.chat_history,
            )
            st.rerun()


restore_session_from_url()
ensure_new_session_welcome(
    st.session_state.chat_history,
    is_new_session=(
        not st.session_state.get("session_id")
        and not st.session_state.get("readonly_mode", False)
        and not st.session_state.get("onboarding_action")
    ),
)
if st.session_state.get("readonly_mode", False):
    st.warning("Опубликованная сессия · Только просмотр")
_analyze_registered_attachments()


onboarding_action = st.session_state.get("onboarding_action")
if (
    isinstance(onboarding_action, dict)
    and onboarding_action.get("status") in {"preparing", "processing"}
):
    _process_staged_onboarding_action()
    st.rerun()
elif not st.session_state.analyzed:
    render_sidebar()
    chat_result = render_chat(
        st.session_state.chat_history,
        st.session_state.genre,
        process_pending_ai_request,
        persist_current_session,
        session_id=st.session_state.session_id,
        show_analysis_context=False,
    )
    if chat_result and chat_result["action"] == "send":
        queue_chat_result(chat_result)
        st.rerun()
else:
    pending_payload = st.session_state.get("pendingai_payload")
    if (
        isinstance(pending_payload, dict)
        and st.session_state.get("view_mode") != "settings"
    ):
        render_chat(
            st.session_state.chat_history,
            st.session_state.genre,
            process_pending_ai_request,
            persist_current_session,
            session_id=st.session_state.session_id,
            show_analysis_context=False,
        )
        render_sidebar()
        st.stop()

    render_sidebar()
    try:
        current_source_files = _current_source_files()
        current_audio, current_stem_data = analyze_current_source(
            current_source_files
        )
        reference_audio = get_reference_data()
        analysis_error = None
    except ValueError as error:
        current_source_files = None
        current_audio = None
        current_stem_data = None
        reference_audio = None
        analysis_error = str(error)

    if (
        current_audio is not None
        and not st.session_state.get("readonly_mode", False)
        and not _analysis_matches_current_source(
            st.session_state.analysis_data,
            current_source_files,
        )
    ):
        analysis_snapshot = _analysis_snapshot(
            current_audio,
            current_stem_data,
            current_source_files,
        )
        try:
            with timed_stage("dsp_result_persistence"):
                save_analysis(
                    st.session_state.session_id,
                    st.session_state.user_id,
                    analysis_snapshot,
                )
        except (RuntimeError, ValueError, OSError) as error:
            st.error(f"Не удалось сохранить результаты анализа: {error}")
            st.stop()
        st.session_state.analysis_data = analysis_snapshot

    current_dsp_context = (
        build_structured_analysis_metrics(
            current_audio,
            current_stem_data,
            current_source_files,
            st.session_state.analysis_mode,
            ANALYSIS_ALGORITHM_VERSION,
            reference_data=reference_audio,
            reference_file=_reference_file_info(),
            attachment_profiles=_active_attachment_profiles(),
        )
        if (
            current_source_files is not None
            and (
                current_audio is not None
                or current_stem_data is not None
                or _active_attachment_profiles()
            )
        )
        else None
    )

    with st.container():
        if analysis_error:
            st.error(analysis_error)
        if st.session_state.get("readonly_mode", False):
            st.session_state.view_mode = "chat"
        if st.session_state.view_mode == "settings":
            settings_result = render_settings(
                st.session_state.segments,
                st.session_state.vibe_description,
                track_name=(
                    st.session_state.display_name
                    or st.session_state.track_name
                ),
                genre=st.session_state.genre,
                audio_data=current_audio,
                stem_data=current_stem_data,
                chat_history=st.session_state.chat_history,
            )

            if settings_result and settings_result["action"] == "segments_updated":
                st.session_state.analysis_data = None
                persist_current_session()
                st.rerun()

            if settings_result and settings_result["action"] == "close":
                st.session_state.view_mode = "chat"
                st.rerun()

            if (
                settings_result
                and settings_result["action"] == "apply"
                and st.session_state.pendingai_request
            ):
                st.warning(
                    "Дождитесь ответа ИИ, чтобы загрузить новую версию"
                )

            if (
                settings_result
                and settings_result["action"] == "apply"
                and not st.session_state.pendingai_request
            ):
                selected_mode = settings_result["analysis_mode"]
                if selected_mode == "master":
                    has_master = settings_result["track"] is not None or (
                        st.session_state.analysis_mode == "master"
                        and st.session_state.file_path
                        and Path(st.session_state.file_path).is_file()
                    )
                    if not has_master:
                        st.error("Для режима мастер-трека загрузи мастер-трек.")
                        st.stop()
                else:
                    has_beat = settings_result["beat"] is not None or (
                        st.session_state.analysis_mode == "stems"
                        and st.session_state.beat_path
                        and Path(st.session_state.beat_path).is_file()
                    )
                    has_vocal = settings_result["vocal"] is not None or (
                        st.session_state.analysis_mode == "stems"
                        and st.session_state.vocal_path
                        and Path(st.session_state.vocal_path).is_file()
                    )
                    if not has_beat or not has_vocal:
                        st.error("Для режима стемов загрузи и бит, и вокал.")
                        st.stop()

                st.session_state.vibe_description = settings_result[
                    "vibe_description"
                ]
                old_track_path = st.session_state.file_path
                new_version_uploaded = (
                    settings_result["track"] is not None
                    if settings_result["analysis_mode"] == "master"
                    else any(
                        settings_result[file_key] is not None
                        for file_key in ("beat", "vocal")
                    )
                )
                if settings_result["track"] is not None:
                    old_track_name = st.session_state.track_name
                    st.session_state.track_name = settings_result["track"].name
                    if (
                        not st.session_state.display_name
                        or st.session_state.display_name == old_track_name
                    ):
                        st.session_state.display_name = settings_result["track"].name
                    (
                        st.session_state.file_path,
                        st.session_state.file_refs["track_path"],
                    ) = save_versioned_upload(
                        settings_result["track"],
                        "track",
                    )

                if settings_result["reference"] is not None:
                    (
                        st.session_state.ref_path,
                        st.session_state.file_refs["reference_path"],
                    ) = save_versioned_upload(
                        settings_result["reference"],
                        "reference",
                    )

                if settings_result["beat"] is not None:
                    (
                        st.session_state.beat_path,
                        st.session_state.file_refs["beat_path"],
                    ) = save_versioned_upload(
                        settings_result["beat"],
                        "beat",
                    )
                if settings_result["vocal"] is not None:
                    (
                        st.session_state.vocal_path,
                        st.session_state.file_refs["vocal_path"],
                    ) = save_versioned_upload(
                        settings_result["vocal"],
                        "vocal",
                    )
                st.session_state.analysis_mode = settings_result["analysis_mode"]
                if st.session_state.analysis_mode == "stems":
                    st.session_state.file_path = st.session_state.beat_path
                    st.session_state.file_refs["track_path"] = (
                        st.session_state.file_refs.get("beat_path")
                    )
                if new_version_uploaded:
                    st.session_state.analysis_data = None
                previous_track_for_graph = (
                    old_track_path
                    if (
                        st.session_state.analysis_mode == "master"
                        and st.session_state.file_path != old_track_path
                    )
                    else None
                )
                if new_version_uploaded:
                    update_question = (
                        "Я только что загрузил новую версию трека после правок."
                    )
                else:
                    update_question = (
                        "Я обновил настройки. Оцени текущий трек и подскажи, "
                        "что попробовать дальше."
                    )
                if st.session_state.vibe_description:
                    update_question += (
                        f"\nМои мысли о треке: "
                        f"{st.session_state.vibe_description}"
                    )
                elif new_version_uploaded:
                    update_question += (
                        " Оцени, что изменилось и что попробовать дальше."
                    )
                queue_ai_request(
                    update_question,
                    "settings",
                    previous_track_for_graph,
                    new_version_uploaded,
                )
                st.rerun()
        else:
            chat_result = render_chat(
                st.session_state.chat_history,
                st.session_state.genre,
                process_pending_ai_request,
                persist_current_session,
                session_id=st.session_state.session_id,
                dsp_context=current_dsp_context,
            )

            if chat_result and chat_result["action"] == "send":
                queue_chat_result(chat_result, current_dsp_context)
                st.rerun()

            if chat_result and chat_result["action"] == "consolidate":
                queue_ai_request(
                    "Подведи итог тому, что я сегодня узнал.",
                    "consolidation",
                )
                st.rerun()
