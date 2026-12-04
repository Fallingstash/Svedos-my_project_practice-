import logging
import math
import time

import streamlit as st

from utils.aiutils import AIRequestError
from utils.config import (
    MAX_CHAT_MESSAGE_CHARS,
    MESSAGE_LIMIT_MESSAGE,
    get_message_limit,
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
        "spectralcentroid": "Спектральный центроид",
        "short_term_lufs_variance": "Разброс краткосрочной громкости",
    }
    units = dsp_context.get("metric_units", {})
    entries = []
    for role, source in dsp_context.get("sources", {}).items():
        if not isinstance(source, dict):
            continue
        data = source.get("metrics")
        if not isinstance(data, dict):
            continue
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
                        "unit": units.get(key, ""),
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
                    "unit": units.get("top_peaks", ""),
                }
            )

        segments = data.get("segment_analyses")
        entries.append(
            {
                "role": {
                    "master": "Мастер-трек",
                    "beat": "Бит",
                    "vocal": "Вокал",
                }.get(role, role),
                "filename": source.get("file_name") or "файл без имени",
                "sha256": source.get("file_id"),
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
    show_analysis_context=True,
):
    history_started_at = time.perf_counter()
    readonly_mode = st.session_state.get("readonly_mode", False)
    if "pendingai_request" not in st.session_state:
        st.session_state.pendingai_request = False
    if "pendingai_payload" not in st.session_state:
        st.session_state.pendingai_payload = None

    st.subheader(f"💬 ИИ-Наставник (Жанр: {genre})")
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
    consolidate_clicked = st.button(
        "📘 Закрепить знания",
        disabled=(
            not chat_history
            or message_limit_reached
            or st.session_state.pendingai_request
            or readonly_mode
        ),
        use_container_width=True,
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

    if message_limit_reached:
        st.warning(
            f"{MESSAGE_LIMIT_MESSAGE} "
            "Использовано 10 из 10 сообщений этой сессии. "
            "Новая платная версия пока недоступна; оплата не подключена."
        )

    chat_box = st.container(height=600)
    with chat_box:
        for message in chat_history:
            if message["role"] == "system":
                if message.get(REQUEST_MARKER):
                    continue
                st.info(message["content"])
                continue
            with st.chat_message(message["role"]):
                st.write(message["content"])
                request_marker = message.get(REQUEST_MARKER)
                if (
                    isinstance(request_marker, dict)
                    and request_marker.get("status") == "abandoned"
                ):
                    st.caption(
                        "Запрос сохранён в истории, но не отправлен повторно."
                    )
    record_timing("chat_history_render", history_started_at)

    if st.session_state.pendingai_request:
        if process_pending_request is None or save_history is None:
            st.error("Для обработки ожидающего запроса не настроен обработчик ИИ.")
            return None
        _process_pending_request(chat_history, process_pending_request, save_history)

    controls_started_at = time.perf_counter()
    st.progress(
        remaining_percent / 100,
        text=f"Использовано {used_messages} из {message_limit} сообщений "
        "(бесплатный лимит)",
    )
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

    user_question = st.chat_input(
        "Задай вопрос...",
        max_chars=MAX_CHAT_MESSAGE_CHARS,
        disabled=(
            message_limit_reached
            or readonly_mode
            or bool(st.session_state.get("pendingai_payload"))
        ),
    )

    settings_clicked = st.button(
        "⚙️ Настройки трека",
        key="chat_settings_button",
        use_container_width=True,
        disabled=readonly_mode,
    )

    record_timing("chat_controls_render", controls_started_at)
    if settings_clicked:
        return {"action": "settings"}
    if consolidate_clicked:
        return {"action": "consolidate"}
    if user_question:
        return {"action": "send", "question": user_question}
    return None
