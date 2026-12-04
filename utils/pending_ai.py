import logging
from copy import deepcopy
from uuid import uuid4

from utils.config import (
    MAX_CHAT_MESSAGE_CHARS,
    MESSAGE_LIMIT_MESSAGE,
    MESSAGE_TOO_LONG_MESSAGE,
    RATE_LIMIT_MESSAGE,
    get_message_limit,
)
from utils.metric_attachments import build_metric_attachment_snapshot


REQUEST_MARKER = "_svedos_ai_request"
logger = logging.getLogger(__name__)


def _request_payload(state, marker):
    try:
        attempt = max(1, int(marker.get("attempt", 1)))
    except (TypeError, ValueError):
        attempt = 1
    return {
        "request_id": marker.get("id"),
        "session_id": marker.get("session_id") or state.get("session_id"),
        "kind": marker.get("kind", "chat"),
        "question": marker.get("question", ""),
        "previous_track_path": None,
        "new_version": bool(marker.get("new_version")),
        "attempt": attempt,
        "error_category": marker.get("error_category"),
        "attached_metrics_snapshot": deepcopy(
            marker.get("attached_metrics_snapshot", {})
        ),
    }


def _matches_active_session(state, payload):
    request_session_id = payload.get("session_id")
    active_session_id = state.get("session_id")
    return (
        not request_session_id
        or not active_session_id
        or request_session_id == active_session_id
    )


def _log_lifecycle(
    event,
    payload,
    status=None,
    error_type=None,
    error_category=None,
):
    logger.info(
        "AI request lifecycle request_id=%s session_id=%s attempt=%s "
        "state=%s event=%s error_type=%s error_category=%s",
        payload.get("request_id"),
        payload.get("session_id"),
        payload.get("attempt", 1),
        status,
        event,
        error_type,
        error_category,
    )


def _latest_request_marker(chat_history):
    for message in reversed(chat_history):
        marker = message.get(REQUEST_MARKER)
        if isinstance(marker, dict):
            return message, marker
    return None, None


def queue_ai_request(
    state,
    question,
    kind,
    persist_session,
    allow_request,
    user_id,
    ip_address=None,
    previous_track_path=None,
    new_version=False,
    attached_metrics_snapshot=None,
):
    if state.get("readonly_mode", False):
        state["pendingai_error"] = (
            "Опубликованная сессия доступна только для просмотра."
        )
        state["view_mode"] = "chat"
        return False
    if kind == "chat" and len(question) > MAX_CHAT_MESSAGE_CHARS:
        state["pendingai_error"] = MESSAGE_TOO_LONG_MESSAGE
        state["view_mode"] = "chat"
        return False
    if state.get("pendingai_request") or state.get("pendingai_payload"):
        state["pendingai_error"] = (
            "Предыдущий запрос ещё не завершён. Повторите его, прежде чем "
            "отправлять новое сообщение."
        )
        state["view_mode"] = "chat"
        return False

    chat_history = state["chat_history"]
    marker_message, marker = _latest_request_marker(chat_history)
    if marker and marker.get("status") in {"queued", "processing", "failed"}:
        payload = _request_payload(state, marker)
        if not _matches_active_session(state, payload):
            state["pendingai_error"] = (
                "Незавершённый запрос принадлежит другой сессии."
            )
            state["pendingai_payload"] = None
            state["pendingai_request"] = False
            _log_lifecycle("session_mismatch", payload, marker.get("status"))
            return False
        state["pendingai_error"] = (
            "В истории есть необработанный запрос. Повторите его, прежде чем "
            "отправлять новое сообщение."
        )
        state["pendingai_payload"] = payload
        state["pendingai_request"] = False
        _log_lifecycle("blocked_by_unfinished_request", payload, marker.get("status"))
        return False

    message_count = sum(
        message.get("role") == "user" for message in chat_history
    )
    if message_count >= get_message_limit():
        if kind == "settings":
            persist_session()
        state["pendingai_error"] = MESSAGE_LIMIT_MESSAGE
        state["view_mode"] = "chat"
        return False

    if not allow_request(user_id, ip_address):
        if not persist_session():
            state["pendingai_error"] = (
                "Не удалось сохранить сессию перед проверкой лимита запросов."
            )
            return False
        state["pendingai_error"] = RATE_LIMIT_MESSAGE
        state["view_mode"] = "chat"
        return False

    request_id = str(uuid4())
    session_id = state.get("session_id")
    marker = {
        "id": request_id,
        "session_id": session_id,
        "kind": kind,
        "question": question,
        "status": "queued",
        "new_version": bool(new_version),
        "attempt": 1,
        "attached_metrics_snapshot": deepcopy(
            attached_metrics_snapshot or {}
        ),
    }
    if kind != "consolidation":
        chat_history.append(
            {
                "role": "user",
                "content": question,
                REQUEST_MARKER: marker,
                "_svedos_attached_metrics": deepcopy(
                    marker["attached_metrics_snapshot"]
                ),
            }
        )
    else:
        chat_history.append(
            {
                "role": "system",
                "content": "",
                REQUEST_MARKER: marker,
            }
        )

    try:
        persisted = persist_session()
    except Exception as error:
        persisted = False
        logger.error(
            "AI request lifecycle request_id=%s session_id=%s attempt=1 "
            "state=queued event=persist_failed error_type=%s",
            request_id,
            session_id,
            type(error).__name__,
        )
    if not persisted:
        marker["blocked_reason"] = "session_persist_failed"
        marker["error_category"] = "session_persist_failed"
        state["pendingai_error"] = (
            "Не удалось сохранить запрос перед запуском AI. "
            "Повторите сохранение, чтобы запустить уже сохранённое сообщение."
        )
        state["pendingai_payload"] = {
            "request_id": request_id,
            "session_id": session_id,
            "kind": kind,
            "question": question,
            "previous_track_path": previous_track_path,
            "new_version": new_version,
            "attempt": 1,
            "attached_metrics_snapshot": deepcopy(
                marker["attached_metrics_snapshot"]
            ),
            "error_category": "session_persist_failed",
        }
        state["pendingai_request"] = False
        state["view_mode"] = "chat"
        _log_lifecycle(
            "pending_registered",
            state["pendingai_payload"],
            "queued",
            error_category="session_persist_failed",
        )
        return False

    state["pendingai_payload"] = {
        "request_id": request_id,
        "session_id": session_id,
        "kind": kind,
        "question": question,
        "previous_track_path": previous_track_path,
        "new_version": new_version,
        "attempt": 1,
        "attached_metrics_snapshot": deepcopy(
            marker["attached_metrics_snapshot"]
        ),
    }
    state["pendingai_request"] = True
    state["pendingai_error"] = None
    state["view_mode"] = "chat"
    _log_lifecycle("queued", state["pendingai_payload"], "queued")
    _log_lifecycle("pending_registered", state["pendingai_payload"], "queued")
    return True


def queue_chat_request(
    state,
    question,
    persist_session,
    allow_request,
    user_id,
    ip_address,
    dsp_context,
):
    snapshot = build_metric_attachment_snapshot(
        dsp_context,
        state.get("attachedmetrics", []),
    )
    queued = queue_ai_request(
        state,
        question,
        "chat",
        persist_session,
        allow_request,
        user_id,
        ip_address,
        attached_metrics_snapshot=snapshot,
    )
    if queued:
        state["attachedmetrics"] = []
    return queued


def restore_pending_ai_request(state, chat_history):
    marker_message, marker = _latest_request_marker(chat_history)
    if not marker or marker.get("status") not in {
        "queued",
        "processing",
        "failed",
    }:
        state["pendingai_request"] = False
        state["pendingai_payload"] = None
        state["pendingai_error"] = None
        return

    payload = _request_payload(state, marker)
    if not _matches_active_session(state, payload):
        state["pendingai_request"] = False
        state["pendingai_payload"] = None
        state["pendingai_error"] = (
            "Незавершённый запрос относится к другой сессии и не будет запущен."
        )
        _log_lifecycle("restore_session_mismatch", payload, marker.get("status"))
        return
    question = payload["question"]
    if not question and marker_message.get("role") == "user":
        question = marker_message.get("content", "")
    payload["question"] = question
    state["pendingai_payload"] = payload
    _log_lifecycle("restored", payload, marker.get("status"))
    if marker.get("status") == "queued":
        if marker.get("blocked_reason") == "session_persist_failed":
            state["pendingai_request"] = False
            state["pendingai_error"] = (
                "Сообщение сохранено локально в состоянии сессии, но "
                "сохранение сессии не завершилось. Повторите сохранение, "
                "чтобы безопасно запустить запрос."
            )
            payload["error_category"] = "session_persist_failed"
            return
        state["pendingai_request"] = True
        state["pendingai_error"] = None
        return

    state["pendingai_request"] = False
    if marker.get("status") == "processing":
        state["pendingai_error"] = (
            "Запрос был прерван во время обработки. Провайдер мог уже получить "
            "его; повтор может создать ещё один запрос. Повторите только если "
            "ответ не появился."
        )
    else:
        state["pendingai_error"] = marker.get("error_message") or (
            "Не удалось получить ответ на сохранённое сообщение. Его можно "
            "повторить, не отправляя вопрос заново."
        )


def resume_queued_ai_request(state, chat_history):
    payload = state.get("pendingai_payload")
    if not isinstance(payload, dict) or state.get("pendingai_request"):
        return False
    _, marker = _latest_request_marker(chat_history)
    if (
        not marker
        or marker.get("id") != payload.get("request_id")
        or marker.get("status") != "queued"
        or marker.get("blocked_reason") != "session_persist_failed"
        or not _matches_active_session(state, payload)
    ):
        return False
    marker.pop("blocked_reason", None)
    payload.pop("error_category", None)
    state["pendingai_error"] = None
    state["pendingai_request"] = True
    attachment = marker.get("attached_metrics_snapshot")
    if (
        isinstance(attachment, dict)
        and attachment.get("selected_metrics")
    ):
        state["attachedmetrics"] = []
    _log_lifecycle("queued_request_resumed", payload, "queued")
    return True


def retry_pending_ai_request(state, chat_history):
    payload = state.get("pendingai_payload")
    if not isinstance(payload, dict) or state.get("pendingai_request"):
        return False
    _, marker = _latest_request_marker(chat_history)
    if not marker or marker.get("id") != payload.get("request_id"):
        return False
    if marker.get("blocked_reason") == "session_persist_failed":
        return False
    if not _matches_active_session(state, payload):
        state["pendingai_error"] = (
            "Нельзя повторить запрос из другой сессии."
        )
        return False
    if marker.get("status") == "completed":
        state["pendingai_payload"] = None
        state["pendingai_error"] = None
        return False
    try:
        attempt = max(1, int(marker.get("attempt", 1))) + 1
    except (TypeError, ValueError):
        attempt = 2
    marker["attempt"] = attempt
    marker["status"] = "queued"
    payload["attempt"] = attempt
    marker.pop("error_category", None)
    marker.pop("error_type", None)
    marker.pop("error_message", None)
    payload.pop("error_category", None)
    state["pendingai_error"] = None
    state["pendingai_request"] = True
    _log_lifecycle("retry_queued", payload, "queued")
    return True


def abandon_pending_ai_request(state, chat_history, persist_session):
    payload = state.get("pendingai_payload")
    if not isinstance(payload, dict) or state.get("pendingai_request"):
        return False
    _, marker = _latest_request_marker(chat_history)
    if (
        not marker
        or marker.get("id") != payload.get("request_id")
        or marker.get("status") != "failed"
        or not _matches_active_session(state, payload)
    ):
        return False
    if marker.get("error_category") not in {
        "context_length_exceeded",
        "context_compaction_failed",
        "output_token_limit",
    }:
        return False
    marker["status"] = "abandoned"
    state["pendingai_request"] = False
    state["pendingai_payload"] = None
    state["pendingai_error"] = None
    try:
        persisted = persist_session()
    except Exception as error:
        persisted = False
        logger.error(
            "AI request lifecycle request_id=%s session_id=%s attempt=%s "
            "state=failed event=abandon_persist_failed error_type=%s",
            payload.get("request_id"),
            payload.get("session_id"),
            payload.get("attempt", 1),
            type(error).__name__,
        )
    if not persisted:
        marker["status"] = "failed"
        state["pendingai_payload"] = payload
        state["pendingai_error"] = (
            "Не удалось сохранить состояние запроса. Исходное сообщение "
            "сохранено; попробуйте продолжить позже."
        )
        return False
    _log_lifecycle("abandoned_for_new_question", payload, "abandoned")
    return True


def begin_pending_ai_request(state, chat_history, persist_session):
    payload = state.get("pendingai_payload")
    if not isinstance(payload, dict) or not state.get("pendingai_request"):
        return False
    _, marker = _latest_request_marker(chat_history)
    if not marker or marker.get("id") != payload.get("request_id"):
        state["pendingai_request"] = False
        state["pendingai_error"] = (
            "Не удалось восстановить ожидающий AI-запрос из истории сессии."
        )
        _log_lifecycle("start_marker_missing", payload, "failed")
        return False
    if not _matches_active_session(state, payload):
        state["pendingai_request"] = False
        state["pendingai_error"] = (
            "Запрос отменён: активна другая сессия."
        )
        _log_lifecycle("start_session_mismatch", payload, marker.get("status"))
        return False
    if marker.get("status") != "queued":
        state["pendingai_request"] = False
        state["pendingai_error"] = (
            "Запрос уже обрабатывается или завершён. Обновите состояние сессии."
        )
        _log_lifecycle("start_rejected", payload, marker.get("status"))
        return False
    if marker.get("blocked_reason") == "session_persist_failed":
        state["pendingai_request"] = False
        state["pendingai_error"] = (
            "Сначала необходимо сохранить сессию; запрос пока не отправлен."
        )
        _log_lifecycle("start_blocked_by_persistence", payload, "queued")
        return False
    marker["status"] = "processing"
    state["pendingai_request"] = False
    _log_lifecycle("processing", payload, "processing")
    try:
        persisted = persist_session()
    except Exception as error:
        persisted = False
        logger.error(
            "AI request lifecycle request_id=%s session_id=%s attempt=%s "
            "state=queued event=preflight_persist_failed error_type=%s",
            payload.get("request_id"),
            payload.get("session_id"),
            payload.get("attempt", 1),
            type(error).__name__,
        )
    if not persisted:
        marker["status"] = "queued"
        state["pendingai_error"] = (
            "Не удалось сохранить состояние запроса перед отправкой AI."
        )
        _log_lifecycle("preflight_persist_failed", payload, "queued")
        return False
    return True


def complete_pending_ai_request(state, chat_history, payload, answer):
    request_id = payload["request_id"]
    marker_message, marker = _latest_request_marker(chat_history)
    if (
        not marker
        or marker.get("id") != request_id
        or marker.get("status") != "processing"
        or not _matches_active_session(state, payload)
    ):
        raise ValueError("AI-запрос больше не связан с текущей историей.")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("AI вернул пустой ответ; запрос нельзя завершить.")
    if not any(
        message.get("role") == "assistant"
        and message.get("_svedos_request_id") == request_id
        for message in chat_history
    ):
        chat_history.append(
            {
                "role": "assistant",
                "content": answer,
                "_svedos_request_id": request_id,
            }
        )
    marker["status"] = "completed"
    state["pendingai_request"] = False
    state["pendingai_payload"] = None
    state["pendingai_error"] = None
    _log_lifecycle("completed", payload, "completed")
    return marker_message


def fail_pending_ai_request(state, chat_history, payload, error):
    if not _matches_active_session(state, payload):
        _log_lifecycle(
            "stale_failure_ignored",
            payload,
            "failed",
            type(error).__name__,
            getattr(error, "category", "unexpected_error"),
        )
        return False
    _, marker = _latest_request_marker(chat_history)
    if not marker or marker.get("id") != payload.get("request_id"):
        state["pendingai_request"] = False
        state["pendingai_error"] = str(error)
        _log_lifecycle(
            "failure_marker_missing",
            payload,
            "failed",
            type(error).__name__,
        )
        return False
    marker["status"] = "failed"
    marker["error_category"] = getattr(
        error,
        "category",
        "unexpected_error"
        if not isinstance(error, (ValueError, RuntimeError, OSError))
        else "request_processing_error",
    )
    marker["error_type"] = type(error).__name__
    marker["error_message"] = str(error)
    state["pendingai_request"] = False
    state["pendingai_payload"] = payload
    payload["error_category"] = marker["error_category"]
    state["pendingai_error"] = str(error)
    _log_lifecycle(
        "failed",
        payload,
        "failed",
        type(error).__name__,
        marker["error_category"],
    )
    return True
