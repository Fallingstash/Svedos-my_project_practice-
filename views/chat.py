import logging
import math
import time
from uuid import uuid4

import streamlit as st

from utils.aiutils import AIRequestError
from utils.config import (
    MAX_CHAT_MESSAGE_CHARS,
    MESSAGE_LIMIT_MESSAGE,
    OWNFLOW_WELCOME_MESSAGE,
    get_message_limit,
)
from utils.audioutils import ANALYSIS_ALGORITHM_VERSION
from utils.attachment_registry import (
    analysis_status_for_attachment,
    normalize_role,
)
from views.audio_context import (
    ATTACHMENT_ROLE_LABELS,
    render_turn_audio_analytics,
)
from utils.pending_ai import (
    REQUEST_MARKER,
    abandon_pending_ai_request,
    begin_pending_ai_request,
    complete_pending_ai_request,
    fail_pending_ai_request,
    retry_pending_ai_request,
    resume_queued_ai_request,
)
from utils.timing import record_timing


logger = logging.getLogger(__name__)


def ensure_new_session_welcome(
    chat_history,
    is_new_session,
    welcome_message=OWNFLOW_WELCOME_MESSAGE,
):
    if is_new_session and not chat_history:
        chat_history.append(
            {
                "role": "assistant",
                "content": welcome_message,
                "_svedos_welcome": True,
            }
        )
        return True
    return False


def _store_chat_submission(session_state, chat_input, session_id):
    if chat_input is None:
        return False
    current = session_state.get("pending_chat_submission")
    if isinstance(current, dict) and current.get("status") in {
        "captured",
        "dispatching",
    }:
        return False

    if isinstance(chat_input, str):
        user_question = chat_input
        uploaded_files = []
    elif isinstance(chat_input, dict):
        user_question = str(chat_input.get("text") or "")
        uploaded_files = list(chat_input.get("files") or [])
    else:
        user_question = str(getattr(chat_input, "text", "") or "")
        uploaded_files = list(getattr(chat_input, "files", []) or [])
    if not user_question.strip() and uploaded_files:
        user_question = "Проанализируй прикреплённый аудиофайл."
    if not user_question.strip():
        return False

    request_id = str(uuid4())
    session_state["pending_chat_submission"] = {
        "request_id": request_id,
        "session_id": session_id,
        "question": user_question,
        "attachments": uploaded_files,
        "attachments_snapshot": [
            {
                "file_id": str(uuid4()),
                "name": uploaded_file.name,
                "role": "unknown",
                "upload_status": "подготовка",
                "analysis_status": "ожидает анализа",
            }
            for uploaded_file in uploaded_files
        ],
        "status": "captured",
    }
    return True


def _capture_chat_submission(widget_key):
    _store_chat_submission(
        st.session_state,
        st.session_state.get(widget_key),
        st.session_state.get("session_id"),
    )


def _assistant_analysis_file_ids(message, chat_history):
    analysis_snapshot = message.get("_svedos_analysis_snapshot")
    if isinstance(analysis_snapshot, list):
        return list(
            dict.fromkeys(
                item.get("file_id")
                for item in analysis_snapshot
                if isinstance(item, dict) and item.get("file_id")
            )
        )

    file_ids = message.get("_svedos_analysis_file_ids")
    if isinstance(file_ids, list):
        return list(dict.fromkeys(file_id for file_id in file_ids if file_id))

    request_id = message.get("_svedos_request_id")
    if not request_id:
        return []
    request_message = next(
        (
            item
            for item in chat_history
            if item.get("role") == "user"
            and isinstance(item.get(REQUEST_MARKER), dict)
            and item[REQUEST_MARKER].get("id") == request_id
        ),
        None,
    )
    if request_message is None:
        return []
    attachments = request_message.get("_svedos_attachments", [])
    if not isinstance(attachments, list):
        attachments = request_message.get(REQUEST_MARKER, {}).get(
            "attachments_snapshot",
            [],
        )
    return list(
        dict.fromkeys(
            attachment.get("file_id")
            for attachment in attachments
            if isinstance(attachment, dict) and attachment.get("file_id")
        )
    )


def _has_non_welcome_messages(chat_history):
    return any(
        message.get("role") in {"user", "assistant"}
        and not message.get("_svedos_welcome")
        for message in chat_history
        if isinstance(message, dict)
    )


def _chat_history_container_key(session_id):
    return f"chat_history_{session_id or 'new'}"


def _analysis_context_entries(dsp_context):
    if not isinstance(dsp_context, dict):
        return []
    metric_names = {
        "loudness": "Интегральная громкость",
        "max_short_term_lufs": "Максимальный краткосрочный уровень",
        "rms_dbfs": "RMS",
        "max_peak_db": "Пиковый уровень",
        "true_peak_db": "True Peak",
        "crest_factor": "Crest Factor",
        "plr": "PLR",
        "stereo_width_pct": "Стерео-ширина",
        "stereo_width_db": "Стерео-ширина, дБ",
        "phase_correlation": "Фазовая корреляция",
        "frequency_bands_db": "Энергия частотных полос",
        "spectralcentroid": "Спектральный центроид",
        "short_term_lufs_variance": "Разброс краткосрочной громкости",
    }
    units = dsp_context.get("metric_units", {})
    entries = []
    profile_sources = dsp_context.get("profiles")
    if not isinstance(profile_sources, list):
        profile_sources = [
            {"role": role, **source}
            for role, source in dsp_context.get("sources", {}).items()
            if isinstance(source, dict)
        ]
    for source in profile_sources:
        if not isinstance(source, dict):
            continue
        role = source.get("role", "unknown")
        data = source.get("metrics")
        if not isinstance(data, dict):
            data = {}
        source_units = source.get("metric_units")
        if not isinstance(source_units, dict):
            source_units = units
        metric_rows = []
        for key, label in metric_names.items():
            if key not in data:
                continue
            value = data[key]
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                metric_rows.append(
                    {
                        "label": label,
                        "value": f"{float(value):.2f}",
                        "unit": source_units.get(key, ""),
                    }
                )
            elif value is None:
                metric_rows.append(
                    {"label": label, "value": "нет данных", "unit": ""}
                )

        peaks = data.get("top_peaks")
        if isinstance(peaks, list):
            metric_rows.append(
                {
                    "label": "Выраженные спектральные пики",
                    "value": "; ".join(
                        f"{float(peak[0]):.1f} Гц "
                        f"({float(peak[1]):.1f} дБ относительного уровня)"
                        for peak in peaks
                        if (
                            isinstance(peak, (list, tuple))
                            and len(peak) >= 2
                            and isinstance(peak[0], (int, float))
                            and isinstance(peak[1], (int, float))
                            and all(
                                math.isfinite(float(component))
                                for component in peak[:2]
                            )
                        )
                    )
                    or "выраженных пиков не найдено",
                    "unit": source_units.get("top_peaks", ""),
                }
            )

        segments = data.get("segment_analyses")
        entries.append(
            {
                "role": {
                    "master": "Мастер-трек",
                    "beat": "Бит",
                    "vocal": "Вокал",
                    "reference": "Референс",
                    "track": "Мой трек",
                    "stem": "Отдельный стем",
                }.get(role, role),
                "filename": (
                    source.get("file_name")
                    or source.get("filename")
                    or "файл без имени"
                ),
                "sha256": source.get("file_id"),
                "analysis_status": source.get(
                    "analysis_status",
                    "completed",
                ),
                "algorithm_version": source.get(
                    "algorithm_version",
                    dsp_context.get("analysis_algorithm_version"),
                ),
                "error": source.get("error"),
                "metrics": metric_rows,
                "segments": segments if isinstance(segments, list) else [],
            }
        )
    return entries


def _render_analysis_context(dsp_context):
    with st.expander(
        "DSP-контекст, передаваемый AI",
        expanded=False,
    ):
        entries = _analysis_context_entries(dsp_context)
        if not entries:
            st.caption(
                "Для текущего материала нет сохранённых результатов анализа."
            )
            return

        for entry in entries:
            identity = entry["sha256"]
            suffix = (
                f" · ID `{identity[:12]}`"
                if isinstance(identity, str)
                else ""
            )
            st.markdown(
                f"**{entry['role']}** · {entry['filename']}{suffix}"
            )
            st.caption(
                f"Состояние: {entry['analysis_status']} · "
                f"Алгоритм: {entry['algorithm_version']}"
            )
            if entry["error"]:
                st.error(entry["error"])
            if entry["metrics"]:
                for metric in entry["metrics"]:
                    st.caption(
                        f"{metric['label']}: {metric['value']}"
                        + (f" {metric['unit']}" if metric["unit"] else "")
                    )
            st.caption(
                f"Анализированных сегментов: {len(entry['segments'])}"
            )
            for segment in entry["segments"]:
                st.json(segment)

        st.json(dsp_context)

        st.caption(
            "Показан тот же структурированный блок показателей, который "
            "включается в запрос. Пики и уровни частотных полос входят в "
            "этот JSON; сравнение с референсом и ход диалога передаются "
            "отдельно."
        )


def _process_pending_request(chat_history, process_pending_request, save_history):
    payload = st.session_state.pendingai_payload
    if not begin_pending_ai_request(
        st.session_state,
        chat_history,
        save_history,
    ):
        st.error(
            st.session_state.get("pendingai_error")
            or "Не удалось безопасно запустить ожидающий запрос."
        )
        return False
    logger.info(
        "AI request lifecycle event=generation_started request_id=%s "
        "session_id=%s attempt=%s",
        payload.get("request_id"),
        payload.get("session_id"),
        payload.get("attempt", 1),
    )

    try:
        with st.spinner("ИИ анализирует..."):
            answer = process_pending_request(payload)
        if not isinstance(answer, str) or not answer.strip():
            raise AIRequestError("ИИ вернул пустой ответ.")
    except Exception as error:
        display_error = error
        if not isinstance(error, (AIRequestError, ValueError, RuntimeError, OSError)):
            logger.error(
                "AI request lifecycle request_id=%s session_id=%s attempt=%s "
                "state=processing event=handler_exception error_type=%s",
                payload.get("request_id"),
                payload.get("session_id"),
                payload.get("attempt", 1),
                type(error).__name__,
            )
            display_error = AIRequestError(
                "Внутренняя ошибка обработки запроса "
                f"({type(error).__name__}). Сообщение сохранено; "
                "его можно безопасно повторить.",
                category="unexpected_error",
            )
        fail_pending_ai_request(
            st.session_state,
            chat_history,
            payload,
            display_error,
        )
        save_history()
        logger.info(
            "AI request lifecycle event=generation_failed request_id=%s "
            "session_id=%s attempt=%s error_type=%s error_category=%s",
            payload.get("request_id"),
            payload.get("session_id"),
            payload.get("attempt", 1),
            type(display_error).__name__,
            getattr(display_error, "category", "request_processing_error"),
        )
    else:
        complete_pending_ai_request(
            st.session_state,
            chat_history,
            payload,
            answer,
        )
        save_history()
        logger.info(
            "AI request lifecycle event=generation_completed request_id=%s "
            "session_id=%s attempt=%s",
            payload.get("request_id"),
            payload.get("session_id"),
            payload.get("attempt", 1),
        )
    finally:
        current_payload = st.session_state.get("pendingai_payload")
        if (
            isinstance(current_payload, dict)
            and current_payload.get("request_id") == payload.get("request_id")
            and not st.session_state.get("pendingai_request")
            and st.session_state.get("pendingai_error") is None
        ):
            fail_pending_ai_request(
                st.session_state,
                chat_history,
                payload,
                RuntimeError(
                    "Обработка запроса прервалась. Можно повторить запрос."
                ),
            )
            save_history()
    st.rerun()


def render_chat(
    chat_history,
    genre,
    process_pending_request=None,
    save_history=None,
    session_id=None,
    dsp_context=None,
    show_analysis_context=False,
):
    history_started_at = time.perf_counter()
    readonly_mode = st.session_state.get("readonly_mode", False)
    if "pendingai_request" not in st.session_state:
        st.session_state.pendingai_request = False
    if "pendingai_payload" not in st.session_state:
        st.session_state.pendingai_payload = None

    st.subheader("OwnFlow · Музыкальный помощник")
    if not chat_history:
        st.caption(
            "Например: «Хочу добиться определённого звучания», "
            "«после сведения бит потерял ударность» или "
            "«помоги начать сведение»."
        )
    if show_analysis_context:
        _render_analysis_context(dsp_context)
    logger.info(
        "AI chat lifecycle event=chat_rendered session_id=%s "
        "pending_request_id=%s generation_pending=%s",
        session_id,
        (
            st.session_state.get("pendingai_payload", {}).get("request_id")
            if isinstance(st.session_state.get("pendingai_payload"), dict)
            else None
        ),
        bool(st.session_state.get("pendingai_request")),
    )
    used_messages = sum(
        message["role"] == "user" for message in chat_history
    )
    message_limit = get_message_limit()
    remaining_messages = max(0, message_limit - used_messages)
    remaining_percent = round(remaining_messages / message_limit * 100)
    message_limit_reached = remaining_messages == 0
    latest_analytics_message = next(
        (
            message
            for message in reversed(chat_history)
            if (
                message.get("role") == "assistant"
                and _assistant_analysis_file_ids(message, chat_history)
            )
        ),
        None,
    )

    if st.session_state.get("pendingai_error"):
        st.error(st.session_state.pendingai_error)
        payload = st.session_state.get("pendingai_payload")
        if (
            isinstance(payload, dict)
            and payload.get("error_category") == "session_persist_failed"
        ):
            st.info(
                "Сначала повторите сохранение сессии. Генерация не запускалась."
            )
            if (
                not st.session_state.get("session_save_pending")
                and save_history is not None
                and st.button(
                    "Повторить сохранение и запустить",
                    key=f"resume_ai_after_save_{payload.get('request_id')}",
                    type="primary",
                )
            ):
                if save_history() and resume_queued_ai_request(
                    st.session_state,
                    chat_history,
                ):
                    st.rerun()
                st.error(
                    "Не удалось сохранить сессию. Запрос не запускался."
                )
        can_retry = (
            payload
            and not st.session_state.get("pendingai_request")
            and not readonly_mode
            and payload.get("error_category") != "session_persist_failed"
        )
        if can_retry:
            retry_col, continue_col = st.columns(2)
            if retry_col.button(
                "Повторить запрос",
                key=f"retry_ai_request_{payload.get('request_id', 'unknown')}",
                type="primary",
            ):
                if retry_pending_ai_request(st.session_state, chat_history):
                    st.rerun()
            if payload.get("error_category") in {
                "context_length_exceeded",
                "context_compaction_failed",
                "output_token_limit",
            } and continue_col.button(
                "Продолжить с новым вопросом",
                key=(
                    "continue_after_ai_error_"
                    f"{payload.get('request_id', 'unknown')}"
                ),
            ):
                if save_history is None:
                    st.error("Не настроено сохранение сессии.")
                elif abandon_pending_ai_request(
                    st.session_state,
                    chat_history,
                    save_history,
                ):
                    st.rerun()

    chat_box = st.container(
        height=820,
        key=_chat_history_container_key(session_id),
        autoscroll=False,
    )
    with chat_box:
        for message in chat_history:
            if message["role"] == "system":
                if message.get(REQUEST_MARKER):
                    continue
                st.info(message["content"])
                continue
            with st.chat_message(message["role"]):
                st.write(message["content"])
                attachment_snapshot = message.get("_svedos_attachments")
                if isinstance(attachment_snapshot, list) and attachment_snapshot:
                    for attachment in attachment_snapshot:
                        registry_attachment = next(
                            (
                                item
                                for item in st.session_state.get(
                                    "attachment_registry", []
                                )
                                if item.get("file_id")
                                == attachment.get("file_id")
                            ),
                            attachment,
                        )
                        role = normalize_role(
                            registry_attachment.get("role")
                        )
                        role_label = ATTACHMENT_ROLE_LABELS.get(
                            role,
                            ATTACHMENT_ROLE_LABELS["unknown"],
                        )
                        active_ids = st.session_state.get(
                            "active_attachment_ids",
                            [],
                        )
                        if (
                            isinstance(active_ids, list)
                            and registry_attachment.get("file_id") in active_ids
                        ):
                            analysis_status = analysis_status_for_attachment(
                                registry_attachment,
                                st.session_state.get(
                                    "attachment_analysis_profiles", {}
                                ),
                                ANALYSIS_ALGORITHM_VERSION,
                            )
                            st.caption(
                                f"📎 {attachment.get('name', 'Аудиофайл')} · "
                                f"{role_label} · {analysis_status}"
                            )
                        else:
                            analysis_status = analysis_status_for_attachment(
                                registry_attachment,
                                st.session_state.get(
                                    "attachment_analysis_profiles", {}
                                ),
                                ANALYSIS_ALGORITHM_VERSION,
                            )
                            st.caption(
                                f"📎 {attachment.get('name', 'Аудиофайл')} · "
                                f"{role_label} · {analysis_status} · "
                                "не используется в текущем контексте"
                            )
                if message["role"] == "assistant":
                    analysis_file_ids = _assistant_analysis_file_ids(
                        message,
                        chat_history,
                    )
                    render_turn_audio_analytics(
                        analysis_file_ids,
                        save_history=save_history,
                        session_id=session_id,
                        request_id=message.get("_svedos_request_id"),
                        analysis_snapshot=message.get(
                            "_svedos_analysis_snapshot"
                        ),
                        previous_master_snapshot=message.get(
                            "_svedos_analysis_previous_master_profile"
                        ),
                        allow_file_management=(
                            message is latest_analytics_message
                        ),
                    )
                request_marker = message.get(REQUEST_MARKER)
                if isinstance(request_marker, dict) and request_marker.get(
                    "status"
                ) in {"preparing", "queued", "processing"}:
                    st.caption(
                        {
                            "preparing": "Подготавливаю вложения…",
                            "queued": "В очереди на анализ…",
                            "processing": "Анализирую…",
                        }[request_marker["status"]]
                    )
                if (
                    isinstance(request_marker, dict)
                    and request_marker.get("status") == "abandoned"
                ):
                    st.caption(
                        "Запрос сохранён в истории, но не отправлен повторно."
                    )
        draft_message_placeholder = st.empty()
    record_timing("chat_history_render", history_started_at)

    controls_started_at = time.perf_counter()
    attached_metrics = st.session_state.setdefault("attachedmetrics", [])
    if attached_metrics and not readonly_mode:
        attached_columns = st.columns(min(len(attached_metrics), 4))
        for index, metric_name in enumerate(tuple(attached_metrics)):
            if attached_columns[index % len(attached_columns)].button(
                f"❌ Убрать {metric_name}",
                key=f"attached_metric_remove_{session_id or 'new'}_{index}",
                help=f"Открепить метрику «{metric_name}»",
                use_container_width=True,
            ):
                attached_metrics.remove(metric_name)
                st.rerun()

    chat_input_key = (
        f"chat_composer_{st.session_state.get('chat_upload_generation', 0)}"
    )
    pending_submission = st.session_state.get("pending_chat_submission")
    submission_in_flight = (
        isinstance(pending_submission, dict)
        and pending_submission.get("status") in {"captured", "dispatching"}
    )
    with st.container(key="ownflow_composer"):
        chat_input = st.chat_input(
            "Опиши звучание, проблему или то, что хочешь попробовать...",
            max_chars=MAX_CHAT_MESSAGE_CHARS,
            accept_file="multiple",
            file_type=["wav", "mp3", "flac", "m4a", "ogg", "aac"],
            key=chat_input_key,
            on_submit=_capture_chat_submission,
            args=(chat_input_key,),
            disabled=(
                message_limit_reached
                or readonly_mode
                or bool(st.session_state.get("pendingai_payload"))
                or submission_in_flight
            ),
        )
        action_col, limit_col = st.columns([1, 2])
        consolidate_clicked = action_col.button(
            "Закрепить знания",
            disabled=(
                not _has_non_welcome_messages(chat_history)
                or message_limit_reached
                or st.session_state.pendingai_request
                or readonly_mode
            ),
            type="secondary",
        )
        limit_col.caption(
            f"Лимит: {used_messages}/{message_limit} сообщений · "
            f"осталось {remaining_percent}%"
        )

    record_timing("chat_controls_render", controls_started_at)
    if st.session_state.pendingai_request:
        if process_pending_request is None or save_history is None:
            st.error("Для обработки ожидающего запроса не настроен обработчик ИИ.")
            return None
        _process_pending_request(chat_history, process_pending_request, save_history)

    if consolidate_clicked:
        return {"action": "consolidate"}
    _store_chat_submission(
        st.session_state,
        chat_input,
        session_id,
    )
    submission = st.session_state.get("pending_chat_submission")
    if (
        isinstance(submission, dict)
        and submission.get("status") in {"captured", "dispatching"}
    ):
        user_question = submission["question"]
        uploaded_files = submission["attachments"]
        attachment_drafts = submission["attachments_snapshot"]
        request_id = submission["request_id"]
        draft_message = {
            "role": "user",
            "content": user_question,
            REQUEST_MARKER: {
                "id": request_id,
                "session_id": session_id,
                "kind": "chat",
                "question": user_question,
                "status": "preparing",
                "attempt": 1,
                "attachments_snapshot": attachment_drafts,
            },
            "_svedos_attachments": attachment_drafts,
        }
        existing_draft = next(
            (
                message
                for message in chat_history
                if isinstance(message.get(REQUEST_MARKER), dict)
                and message[REQUEST_MARKER].get("id") == request_id
            ),
            None,
        )
        if existing_draft is None:
            chat_history.append(draft_message)
            with draft_message_placeholder.container():
                with st.chat_message("user"):
                    st.write(user_question)
                    for attachment in attachment_drafts:
                        st.caption(
                            f"📎 {attachment['name']} · загрузка..."
                        )
                    st.caption("Сообщение отправлено · готовлю анализ")
        submission["status"] = "dispatching"
        return {
            "action": "send",
            "question": user_question,
            "attachments": uploaded_files,
            "request_id": request_id,
            "attachments_snapshot": attachment_drafts,
        }
    return None
