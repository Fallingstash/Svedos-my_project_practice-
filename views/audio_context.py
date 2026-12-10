import math
from numbers import Real

import streamlit as st

from utils.audioutils import ANALYSIS_ALGORITHM_VERSION
from utils.attachment_registry import (
    activate_attachment,
    analysis_profile_matches,
    analysis_status_for_attachment,
    normalize_role,
    remove_active_attachment,
    set_attachment_role,
)
from utils.dsp_context import metric_units_for
from views.graph import (
    METRIC_HELP,
    render_attachment_graph,
    render_comparison_graph,
)


ATTACHMENT_ROLE_LABELS = {
    "track": "Основной трек",
    "reference": "Референс",
    "vocal": "Вокал",
    "beat": "Инструментал / бит",
    "stem": "Stem / отдельная дорожка",
    "unknown": "Не определено",
}

_METRIC_LABELS = {
    "loudness": "Интегральная громкость",
    "max_short_term_lufs": "Максимальный краткосрочный уровень",
    "rms_dbfs": "Средний уровень RMS",
    "max_peak_db": "Пиковый уровень отсчётов",
    "true_peak_db": "Оценка True Peak",
    "crest_factor": "Crest Factor",
    "plr": "PLR",
    "stereo_width_pct": "Стерео-ширина",
    "stereo_width_db": "Стерео-ширина в дБ",
    "phase_correlation": "Фазовая корреляция",
    "spectralcentroid": "Спектральный центроид",
    "short_term_lufs_variance": "Разброс краткосрочной громкости",
}
_SUMMARY_METRICS = (
    "loudness",
    "true_peak_db",
    "max_peak_db",
    "stereo_width_pct",
)
_BAND_LABELS = {
    "low_20_250_hz": "Низкие, 20–250 Гц",
    "mid_250_2000_hz": "Средние, 250–2000 Гц",
    "high_2000_16000_hz": "Высокие, 2000–16000 Гц",
}


def _format_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return f"{numeric:.2f}"


def profile_summary(profile):
    result = profile.get("result")
    if not isinstance(result, dict):
        return []
    units = metric_units_for(result)
    summary = []
    for key in _SUMMARY_METRICS:
        value = _format_number(result.get(key))
        if value is None:
            continue
        summary.append(
            (
                _METRIC_LABELS[key],
                value,
                units.get(key, ""),
            )
        )
    return summary


def _metric_lines(metrics):
    units = metric_units_for(metrics)
    lines = []
    for key, label in _METRIC_LABELS.items():
        value = _format_number(metrics.get(key))
        if value is None:
            continue
        unit = units.get(key)
        lines.append(
            f"- **{label}:** {value}" + (f" {unit}" if unit else "")
        )

    bands = metrics.get("frequency_bands_db")
    if isinstance(bands, dict):
        band_unit = units.get("frequency_bands_db", "")
        for key, value in bands.items():
            formatted = _format_number(value)
            if formatted is None:
                continue
            label = _BAND_LABELS.get(key, str(key))
            lines.append(
                f"- **{label}:** {formatted}"
                + (f" {band_unit}" if band_unit else "")
            )

    peaks = metrics.get("top_peaks")
    if isinstance(peaks, list):
        peak_lines = []
        for peak in peaks:
            if not isinstance(peak, (list, tuple)) or len(peak) < 2:
                continue
            frequency = _format_number(peak[0])
            level = _format_number(peak[1])
            if frequency is not None and level is not None:
                peak_lines.append(f"{frequency} Гц ({level} дБ)")
        if peak_lines:
            lines.append(
                "- **Выраженные спектральные пики:** "
                + "; ".join(peak_lines)
            )
    return lines


def full_profile_report(profile):
    result = profile.get("result")
    if not isinstance(result, dict):
        return "Полный DSP-отчёт пока недоступен."

    lines = [
        f"**Версия алгоритма:** "
        f"{profile.get('algorithm_version', ANALYSIS_ALGORITHM_VERSION)}"
    ]
    lines.extend(_metric_lines(result))
    segments = result.get("segment_analyses")
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            name = segment.get("name", "Сегмент")
            start = _format_number(segment.get("start"))
            end = _format_number(segment.get("end"))
            if start is not None and end is not None:
                lines.append(f"\n**{name} · {start}–{end} с**")
            else:
                lines.append(f"\n**{name}**")
            lines.extend(_metric_lines(segment))
    if len(lines) == 1:
        lines.append("Нет доступных измерений.")
    return "\n".join(lines)


def _has_graph_data(result):
    frequencies = result.get("frequencies")
    spectrum = result.get("spectrum")
    return (
        isinstance(frequencies, (list, tuple))
        and isinstance(spectrum, (list, tuple))
        and len(frequencies) == len(spectrum)
        and len(frequencies) >= 2
        and all(_format_number(value) is not None for value in frequencies)
        and all(_format_number(value) is not None for value in spectrum)
    )


_METRIC_DISPLAY_LABELS = {
    "loudness": "Integrated Loudness (LUFS)",
    "max_short_term_lufs": "Max Short-Term Loudness (LUFS)",
    "rms_dbfs": "RMS (dBFS)",
    "max_peak_db": "Sample Peak (dBFS)",
    "true_peak_db": "True Peak (dBTP)",
    "crest_factor": "Crest Factor (dB)",
    "plr": "PLR (dB)",
    "stereo_width_pct": "Stereo Width (%)",
    "stereo_width_db": "Stereo Width (dB)",
    "phase_correlation": "Phase Correlation",
    "spectralcentroid": "Spectral Centroid (Hz)",
    "short_term_lufs_variance": "Short-Term LUFS Variance (dB²)",
    "top_peaks": "Spectral Peaks (Hz / dB)",
}
_METRIC_HELP_KEYS = {
    "loudness": "Громкость (LUFS)",
    "max_short_term_lufs": "Пиковый LUFS",
    "rms_dbfs": "Средний уровень RMS",
    "max_peak_db": "Sample Peak",
    "true_peak_db": "Пиковый уровень (True Peak)",
    "crest_factor": "Crest Factor (Динамика)",
    "plr": "PLR",
    "stereo_width_pct": "Стерео-ширина",
    "stereo_width_db": "Стерео-ширина, дБ",
    "phase_correlation": "Фазовая корреляция",
    "spectralcentroid": "Спектральный центроид",
    "short_term_lufs_variance": "Разброс краткосрочной громкости",
    "top_peaks": "Выраженные спектральные пики",
}


def _metric_value_text(key, value):
    if key == "top_peaks" and isinstance(value, list):
        peaks = [
            f"{float(peak[0]):.1f} Hz / {float(peak[1]):.1f} dB"
            for peak in value
            if (
                isinstance(peak, (list, tuple))
                and len(peak) >= 2
                and _format_number(peak[0]) is not None
                and _format_number(peak[1]) is not None
            )
        ]
        return "; ".join(peaks) if peaks else None
    return _format_number(value)


def _metric_explanation(key, band_label=None):
    if band_label:
        return (
            f"{METRIC_HELP['Частотные полосы']} Диапазон: {band_label}."
        )
    help_key = _METRIC_HELP_KEYS.get(key)
    if help_key:
        return METRIC_HELP[help_key]
    return "Измерение описывает этот сигнал; оценивай его вместе с прослушиванием."


def _profile_metric_rows(result):
    rows = []
    for key, label in _METRIC_DISPLAY_LABELS.items():
        if key not in result:
            continue
        value = _metric_value_text(key, result.get(key))
        if value is None:
            continue
        rows.append(
            {
                "Метрика (единица)": label,
                "Значение": value,
                "Объяснение": _metric_explanation(key),
            }
        )

    bands = result.get("frequency_bands_db")
    if isinstance(bands, dict):
        for key, value in bands.items():
            formatted = _format_number(value)
            if formatted is None:
                continue
            band_label = _BAND_LABELS.get(key, str(key))
            rows.append(
                {
                    "Метрика (единица)": f"{band_label} (dB)",
                    "Значение": formatted,
                    "Объяснение": _metric_explanation(
                        "frequency_bands_db",
                        band_label,
                    ),
                }
            )

    segments = result.get("segment_analyses")
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            segment_name = segment.get("name", "Сегмент")
            for key, label in _METRIC_DISPLAY_LABELS.items():
                if key == "top_peaks" or key not in segment:
                    continue
                value = _metric_value_text(key, segment.get(key))
                if value is None:
                    continue
                rows.append(
                    {
                        "Метрика (единица)": f"{segment_name} · {label}",
                        "Значение": value,
                        "Объяснение": _metric_explanation(key),
                    }
                )
    return rows


def _comparison_metric_rows(master_result, reference_result):
    keys = (
        "loudness",
        "max_short_term_lufs",
        "rms_dbfs",
        "max_peak_db",
        "true_peak_db",
        "crest_factor",
        "plr",
        "stereo_width_pct",
        "stereo_width_db",
        "phase_correlation",
        "spectralcentroid",
        "short_term_lufs_variance",
    )
    rows = []
    for key in keys:
        master_value = _format_number(master_result.get(key))
        reference_value = _format_number(reference_result.get(key))
        if master_value is None or reference_value is None:
            continue
        rows.append(
            {
                "Метрика (единица)": _METRIC_DISPLAY_LABELS[key],
                "Мастер": master_value,
                "Референс": reference_value,
            }
        )

    master_bands = master_result.get("frequency_bands_db")
    reference_bands = reference_result.get("frequency_bands_db")
    if isinstance(master_bands, dict) and isinstance(reference_bands, dict):
        for key in sorted(set(master_bands) & set(reference_bands)):
            master_value = _format_number(master_bands.get(key))
            reference_value = _format_number(reference_bands.get(key))
            if master_value is None or reference_value is None:
                continue
            rows.append(
                {
                    "Метрика (единица)": (
                        f"{_BAND_LABELS.get(key, str(key))} (dB)"
                    ),
                    "Мастер": master_value,
                    "Референс": reference_value,
                }
            )
    return rows


def _is_current_completed_profile(attachment, profile):
    role = normalize_role(attachment.get("role"))
    return (
        isinstance(profile, dict)
        and profile.get("status") == "completed"
        and analysis_profile_matches(
            profile,
            attachment.get("file_id"),
            role,
            attachment.get("sha256"),
            ANALYSIS_ALGORITHM_VERSION,
        )
        and isinstance(profile.get("result"), dict)
    )


def _attachment_for_role(attachments, role):
    return next(
        (
            attachment
            for attachment in attachments
            if normalize_role(attachment.get("role")) == role
        ),
        None,
    )


def _profile_for_role(attachments, profiles, role):
    for attachment in attachments:
        if normalize_role(attachment.get("role")) != role:
            continue
        profile = profiles.get(attachment.get("file_id"), {})
        if _is_current_completed_profile(attachment, profile):
            return attachment, profile
    return None, None


def _valid_previous_master_profile(
    profile,
    previous_master_snapshot=None,
    snapshot_exists=False,
):
    if snapshot_exists:
        previous = previous_master_snapshot
    else:
        analysis_data = st.session_state.get("analysis_data")
        previous = (
            analysis_data.get("previous_master_profile")
            if isinstance(analysis_data, dict)
            else None
        )
    if not isinstance(previous, dict):
        return None
    if (
        not previous.get("explicit_version")
        or not previous.get("previous_sha256")
        or previous.get("previous_sha256") == profile.get("sha256")
        or previous.get("current_sha256") != profile.get("sha256")
    ):
        return None
    result = {
        "frequencies": previous.get("frequencies"),
        "spectrum": previous.get("spectrum"),
    }
    return result if _has_graph_data(result) else None


def _render_profile(profile, attachment, role_label, previous_result=None):
    result = profile.get("result")
    filename = attachment.get("name") or profile.get("filename") or "Аудиофайл"
    st.markdown(f"**{role_label} · {filename}**")
    if _has_graph_data(result):
        render_attachment_graph(
            result,
            filename,
            role_label,
            previous_result=previous_result,
        )
    else:
        st.caption("Спектральный график недоступен для этого профиля.")

    rows = _profile_metric_rows(result)
    if rows:
        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("Для этого профиля нет доступных метрик.")


def _persist_file_context_change(save_history, error_message):
    if save_history is not None and not save_history():
        st.error(error_message)
        return False
    return True


def _render_turn_file_management(
    attachments,
    save_history,
    session_id,
    panel_context_id,
    editable,
):
    readonly_mode = st.session_state.get("readonly_mode", False)
    active_ids = st.session_state.get("active_attachment_ids", [])
    profiles = st.session_state.get("attachment_analysis_profiles", {})
    st.markdown("#### Прикреплённые файлы и роли")
    for attachment in attachments:
        file_id = attachment.get("file_id")
        registered_attachment = None
        if editable:
            registered_attachment = next(
                (
                    item
                    for item in st.session_state.get(
                        "attachment_registry", []
                    )
                    if item.get("file_id") == file_id
                ),
                None,
            )
        current_attachment = registered_attachment or attachment
        role = normalize_role(current_attachment.get("role"))
        role_label = ATTACHMENT_ROLE_LABELS.get(
            role,
            ATTACHMENT_ROLE_LABELS["unknown"],
        )
        snapshot_role = normalize_role(attachment.get("role"))
        if snapshot_role != role:
            role_label += (
                " · в снимке: "
                + ATTACHMENT_ROLE_LABELS.get(
                    snapshot_role,
                    ATTACHMENT_ROLE_LABELS["unknown"],
                )
            )
        filename = (
            current_attachment.get("name")
            or attachment.get("name")
            or "Аудиофайл"
        )
        if editable:
            is_active = file_id in active_ids
            status = analysis_status_for_attachment(
                current_attachment,
                profiles,
                ANALYSIS_ALGORITHM_VERSION,
            )
            status_suffix = (
                " · в контексте" if is_active else " · исключён"
            )
        else:
            status = attachment.get("analysis_status") or "Снимок ответа"
            status_suffix = " · снимок ответа"
        name_col, role_col, status_col, actions_col = st.columns(
            [3.1, 1.7, 2.4, 0.8]
        )
        name_col.caption(f"📎 {filename}")
        role_col.caption(role_label)
        status_col.caption(status + status_suffix)
        if not editable:
            continue
        if not file_id or registered_attachment is None:
            continue
        with actions_col.popover("⋯", help="Действия с файлом"):
            role_options = list(ATTACHMENT_ROLE_LABELS)
            selected_role = st.selectbox(
                "Роль",
                role_options,
                index=role_options.index(role),
                format_func=ATTACHMENT_ROLE_LABELS.get,
                key=(
                    f"turn_file_role_{session_id or 'new'}_"
                    f"{panel_context_id}_{file_id}"
                ),
                disabled=readonly_mode,
            )
            if selected_role != role and not readonly_mode:
                set_attachment_role(
                    st.session_state,
                    file_id,
                    selected_role,
                )
                if _persist_file_context_change(
                    save_history,
                    "Роль изменена, но не удалось сохранить сессию.",
                ):
                    st.rerun()
                return

            if not readonly_mode:
                if is_active:
                    action_label = "Исключить из контекста"
                else:
                    action_label = "Добавить в контекст"
                if st.button(
                    action_label,
                    key=(
                        f"turn_file_context_{session_id or 'new'}_"
                        f"{panel_context_id}_{file_id}"
                    ),
                    use_container_width=True,
                ):
                    if is_active:
                        remove_active_attachment(
                            st.session_state,
                            file_id,
                        )
                    else:
                        activate_attachment(
                            st.session_state,
                            file_id,
                        )
                    if _persist_file_context_change(
                        save_history,
                        "Не удалось сохранить изменение контекста файлов.",
                    ):
                        st.rerun()
                    return


def render_turn_audio_analytics(
    file_ids,
    save_history=None,
    session_id=None,
    request_id=None,
    analysis_snapshot=None,
    previous_master_snapshot=None,
    allow_file_management=True,
):
    if not isinstance(file_ids, list) or not file_ids:
        return

    if isinstance(analysis_snapshot, list):
        snapshot_is_historical = True
        attachments_by_id = {}
        for item in analysis_snapshot:
            if isinstance(item, dict) and item.get("file_id"):
                attachments_by_id.setdefault(
                    item["file_id"],
                    dict(item),
                )
        attachments = list(attachments_by_id.values())
        profiles = {
            attachment["file_id"]: attachment.get("analysis_profile")
            for attachment in attachments
        }
    else:
        snapshot_is_historical = False
        registry = st.session_state.get("attachment_registry", [])
        registry_by_id = {
            item.get("file_id"): item
            for item in registry
            if isinstance(item, dict) and item.get("file_id")
        }
        attachments = [
            registry_by_id[file_id]
            for file_id in dict.fromkeys(file_ids)
            if file_id in registry_by_id
        ]
        profiles = st.session_state.get("attachment_analysis_profiles", {})
    if not attachments:
        return

    if not isinstance(profiles, dict):
        profiles = {}
    completed_results = [
        profile
        for attachment in attachments
        if _is_current_completed_profile(
            attachment,
            (profile := profiles.get(attachment.get("file_id"))),
        )
    ]
    has_saved_profiles = any(
        isinstance(profiles.get(attachment.get("file_id")), dict)
        for attachment in attachments
    )
    panel_context_id = str(
        request_id
        or "_".join(sorted(str(file_id) for file_id in file_ids if file_id))
    )
    with st.expander("Аналитика", expanded=has_saved_profiles):
        if not snapshot_is_historical:
            st.caption(
                "Для этого старого ответа снимок не сохранён; ниже показаны "
                "текущие профили файлов, а не значения на момент ответа."
            )
        _render_turn_file_management(
            attachments,
            save_history,
            session_id,
            panel_context_id,
            editable=allow_file_management,
        )
        for attachment in attachments:
            profile = profiles.get(attachment.get("file_id"))
            if isinstance(profile, dict) and profile.get("status") == "failed":
                st.error(
                    f"Не удалось проанализировать "
                    f"«{attachment.get('name') or 'Аудиофайл'}»: "
                    f"{profile.get('error') or 'причина не указана'}"
                )
            elif profile is None:
                st.caption(
                    f"В снимке нет совместимого DSP-профиля для "
                    f"«{attachment.get('name') or 'Аудиофайл'}»."
                )

        if not completed_results:
            st.caption(
                "В этом снимке пока нет завершённых совместимых DSP-профилей."
            )

        master_attachment, master_profile = _profile_for_role(
            attachments,
            profiles,
            "track",
        )
        master_attachment = master_attachment or _attachment_for_role(
            attachments,
            "track",
        )
        reference_attachment, reference_profile = _profile_for_role(
            attachments,
            profiles,
            "reference",
        )
        reference_attachment = reference_attachment or _attachment_for_role(
            attachments,
            "reference",
        )
        master_previous = (
            _valid_previous_master_profile(
                master_profile,
                previous_master_snapshot,
                snapshot_exists=isinstance(analysis_snapshot, list),
            )
            if master_profile
            else None
        )

        if master_attachment and reference_attachment:
            master_tab, reference_tab, comparison_tab = st.tabs(
                ["Мастер", "Референс", "Сравнение"]
            )
            with master_tab:
                if master_profile:
                    _render_profile(
                        master_profile,
                        master_attachment,
                        "Мастер",
                        master_previous,
                    )
                    if master_previous is None:
                        st.caption("Предыдущей версии пока нет.")
                else:
                    st.caption("Профиль мастера пока недоступен.")
            with reference_tab:
                if reference_profile:
                    _render_profile(
                        reference_profile,
                        reference_attachment,
                        "Референс",
                    )
                else:
                    st.caption("Профиль референса пока недоступен.")
            with comparison_tab:
                if master_profile and reference_profile:
                    master_result = master_profile.get("result")
                    reference_result = reference_profile.get("result")
                else:
                    master_result = None
                    reference_result = None
                if master_result and reference_result and _has_graph_data(
                    master_result
                ) and _has_graph_data(reference_result):
                    render_comparison_graph(
                        master_result,
                        master_attachment.get("name", "Мастер"),
                        reference_result,
                        reference_attachment.get("name", "Референс"),
                        previous_result=master_previous,
                    )
                else:
                    st.caption(
                        "Сравнение появится, когда оба профиля будут "
                        "доступны и будут содержать сопоставимые данные."
                    )
                comparison_rows = (
                    _comparison_metric_rows(master_result, reference_result)
                    if master_result and reference_result
                    else []
                )
                if comparison_rows:
                    st.dataframe(
                        comparison_rows,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption(
                        "Нет метрик, доступных для сопоставления в обоих "
                        "профилях."
                    )
        elif master_attachment:
            master_tab = st.tabs(["Мастер"])[0]
            with master_tab:
                if master_profile:
                    _render_profile(
                        master_profile,
                        master_attachment,
                        "Мастер",
                        master_previous,
                    )
                    if master_previous is None:
                        st.caption("Предыдущей версии пока нет.")
                else:
                    st.caption("Профиль мастера пока недоступен.")
        elif reference_attachment:
            reference_tab = st.tabs(["Референс"])[0]
            with reference_tab:
                if reference_profile:
                    _render_profile(
                        reference_profile,
                        reference_attachment,
                        "Референс",
                    )
                else:
                    st.caption("Профиль референса пока недоступен.")

        rendered_ids = {
            attachment.get("file_id")
            for attachment, profile in (
                (master_attachment, master_profile),
                (reference_attachment, reference_profile),
            )
            if attachment and profile
        }
        for attachment in attachments:
            file_id = attachment.get("file_id")
            if file_id in rendered_ids:
                continue
            profile = profiles.get(file_id)
            if not _is_current_completed_profile(attachment, profile):
                continue
            _render_profile(
                profile,
                attachment,
                ATTACHMENT_ROLE_LABELS.get(
                    normalize_role(attachment.get("role")),
                    ATTACHMENT_ROLE_LABELS["unknown"],
                ),
            )

        if (
            not (master_attachment and reference_attachment)
            and completed_results
        ):
            st.caption(
                "Сравнение появится, когда в этом ходе будут доступны "
                "завершённые профили и мастера, и референса."
            )
