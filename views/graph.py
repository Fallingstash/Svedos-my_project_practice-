import math

import matplotlib.pyplot as plt
import streamlit as st

from utils.audioutils import get_genre_reference_curve
from utils.timing import timed


METRIC_HELP = {
    "Громкость (LUFS)": (
        "Интегральная громкость по шкале LUFS. Значение ориентирует на "
        "общий уровень, но не определяет качество или единое требование "
        "платформы; ориентиры платформ могут меняться. Сравнивай трек "
        "только при одинаковой громкости прослушивания."
    ),
    "Пиковый LUFS": (
        "Максимальный кратковременный LUFS, если окно анализа доступно. "
        "Это ориентир контраста между частями трека, а не доказательство "
        "проблемы или припева."
    ),
    "Пиковый уровень (True Peak)": (
        "Оценка максимального межсэмплового пика. Положительные значения "
        "могут потребовать дополнительной проверки на клиппинг и кодирование, "
        "но сами по себе не доказывают слышимое искажение."
    ),
    "Фазовая корреляция": (
        "Ориентир совпадения левого и правого каналов во времени. Низкое "
        "значение может говорить о риске потерь в моно, но важны прослушивание "
        "и творческий замысел широкого стереозвука."
    ),
    "Crest Factor (Динамика)": (
        "Разница между пиком и средним уровнем. Значение описывает динамику "
        "сигнала, но конкретный порог зависит от жанра, тембра и микса."
    ),
    "Спектральный центроид": (
        "Центр тяжести спектра. Низкий — темный звук (много низов). "
        "Высокий — яркий (много верхов)."
    ),
    "Средний уровень RMS": (
        "Средний уровень энергии сигнала в dBFS. Используй его для "
        "сопоставления плотности только при одинаковом фрагменте и уровне "
        "прослушивания; он не определяет качество микса."
    ),
    "Sample Peak": (
        "Максимальный уровень отдельных цифровых отсчётов. Он показывает "
        "пиковый запас до 0 dBFS, но не учитывает межсэмпловые пики и сам "
        "по себе не доказывает слышимый клиппинг."
    ),
    "PLR": (
        "Разница между True Peak и интегральной громкостью. Это ориентир "
        "динамического запаса; интерпретируй его вместе с аранжировкой, "
        "жанром и прослушиванием."
    ),
    "Стерео-ширина": (
        "Отношение энергии Side к Mid. Показатель описывает ширину сигнала, "
        "но не является целью для увеличения или уменьшения; проверь "
        "совместимость в моно и художественный замысел."
    ),
    "Стерео-ширина, дБ": (
        "Уровень Side относительно Mid в децибелах. Он описывает стерео "
        "баланс, но не подтверждает проблему без прослушивания и проверки "
        "совместимости в моно."
    ),
    "Разброс краткосрочной громкости": (
        "Дисперсия измеренных 3-секундных окон LUFS. Она показывает "
        "изменчивость громкости по времени, но не различает намеренную "
        "динамику и нежелательную нестабильность."
    ),
    "Частотные полосы": (
        "Средний уровень спектра в указанном частотном диапазоне. Это "
        "сравнительное описание распределения энергии, а не целевая "
        "эквализационная кривая."
    ),
    "Выраженные спектральные пики": (
        "Локальные максимумы нормализованного спектра. Они помогают найти "
        "частоты для прослушивания, но не означают автоматически резонанс "
        "или необходимость коррекции."
    ),
}


def _render_metric_grid(
    metrics,
    columns=3,
    key_prefix="metric",
    readonly_mode=False,
):
    for offset in range(0, len(metrics), columns):
        metric_columns = st.columns(columns)
        for column_index, (column, (label, value)) in enumerate(
            zip(metric_columns, metrics[offset : offset + columns])
        ):
            attached_metrics = st.session_state.setdefault("attachedmetrics", [])
            is_attached = label in attached_metrics
            description = METRIC_HELP.get(
                label,
                (
                    f"{label} — дополнительный ориентир по анализу аудио. "
                    "Используй его вместе с прослушиванием."
                ),
            )
            with column.container(border=True):
                st.caption(label, help=description)
                st.markdown(f"### {value}")
                if st.button(
                    "✅ Прикреплено" if is_attached else "Прикрепить к чату",
                    key=(
                        f"attach_metric_{key_prefix}_"
                        f"{offset + column_index}_{label}"
                    ),
                    disabled=is_attached or readonly_mode,
                    use_container_width=True,
                ):
                    attached_metrics.append(label)
                    st.rerun()


@timed("graph_render")
def render_graph(
    audio_data,
    reference_data=None,
    previous_spectrum=None,
    reference_delta="",
    stem_data=None,
    genre_name=None,
    audio_path=None,
    vocal_path=None,
    readonly_mode=False,
):
    with st.container(height=800):
        st.subheader("📊 Спектр трека")

        if audio_path:
            st.audio(audio_path)
        if vocal_path:
            st.audio(vocal_path)

        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(
            audio_data["frequencies"],
            audio_data["spectrum"],
            color="purple",
            label="Бит" if stem_data else "Текущий",
        )

        if stem_data:
            axis.plot(
                stem_data["vocal"]["frequencies"],
                stem_data["vocal"]["spectrum"],
                color="orange",
                alpha=0.8,
                label="Вокал",
            )

        if reference_data is not None:
            axis.plot(
                reference_data["frequencies"],
                reference_data["spectrum"],
                color="green",
                alpha=0.6,
                linestyle="-.",
                label="Референс",
            )
        elif genre_name:
            axis.plot(
                audio_data["frequencies"],
                get_genre_reference_curve(
                    genre_name,
                    audio_data["frequencies"],
                ),
                color="goldenrod",
                alpha=0.9,
                linewidth=1.2,
                linestyle=":",
                label=f"Приблизительный ориентир жанра: {genre_name}",
            )

        if previous_spectrum is not None:
            axis.plot(
                previous_spectrum["frequencies"],
                previous_spectrum["spectrum"],
                color="gray",
                alpha=0.5,
                linestyle="--",
                label="Прошлая версия",
            )

        axis.legend()
        axis.set_xscale("log")
        axis.set_xlim(20, 16000)
        axis.grid(True, which="both", ls="--", alpha=0.5)

        for frequency, db in audio_data["top_peaks"]:
            axis.plot(frequency, db, "ro")

        st.pyplot(figure)
        plt.close(figure)

        if reference_delta:
            with st.expander("Сравнение с референсом"):
                st.write(reference_delta)

        if stem_data:
            st.subheader("Метрики стемов")
            for label, stem in (
                ("Бит", stem_data["beat"]),
                ("Вокал", stem_data["vocal"]),
            ):
                st.markdown(f"**{label}**")
                _render_metric_grid(
                    [
                        (
                            "Громкость (LUFS)",
                            f"{stem['loudness']:.1f}",
                        ),
                        (
                            "Пиковый LUFS",
                            f"{stem.get('max_short_term_lufs'):.1f}"
                            if stem.get("max_short_term_lufs") is not None
                            else "Недостаточно длины",
                        ),
                        (
                            "Пиковый уровень (True Peak)",
                            f"{stem['true_peak_db']:.1f} dBTP",
                        ),
                        (
                            "Фазовая корреляция",
                            f"{stem['phase_correlation']:.2f}",
                        ),
                        (
                            "Спектральный центроид",
                            f"{stem['spectralcentroid']:.0f} Гц",
                        ),
                        ("Стерео-ширина", f"{stem['stereo_width_pct']:.1f}%"),
                        (
                            "PLR",
                            f"{stem['plr']:.1f} дБ"
                            if stem["plr"] is not None
                            else "—",
                        ),
                    ],
                    key_prefix=f"stem_{label}",
                    readonly_mode=readonly_mode,
                )
            st.caption(
                "Разброс LUFS за 3-секундные окна: "
                f"бит — {_format_variance(stem_data['beat'])}, "
                f"вокал — {_format_variance(stem_data['vocal'])}"
            )
        else:
            _render_metric_grid(
                [
                    (
                        "Громкость (LUFS)",
                        f"{audio_data['loudness']:.1f}",
                    ),
                    (
                        "Пиковый LUFS",
                        f"{audio_data.get('max_short_term_lufs'):.1f}"
                        if audio_data.get("max_short_term_lufs") is not None
                        else "Недостаточно длины",
                    ),
                    ("Пиковый уровень (dBFS)", f"{audio_data['max_peak_db']:.1f}"),
                    (
                        "Пиковый уровень (True Peak)",
                        f"{audio_data['true_peak_db']:.1f} dBTP",
                    ),
                    (
                        "Фазовая корреляция",
                        f"{audio_data['phase_correlation']:.2f}",
                    ),
                    (
                        "Спектральный центроид",
                        f"{audio_data['spectralcentroid']:.0f} Гц",
                    ),
                    (
                        "Crest Factor (Динамика)",
                        f"{audio_data['crest_factor']:.1f} дБ",
                    ),
                    ("Стерео-ширина", f"{audio_data['stereo_width_pct']:.1f}%"),
                    (
                        "PLR",
                        f"{audio_data['plr']:.1f} дБ"
                        if audio_data["plr"] is not None
                        else "—",
                    ),
                    (
                        "Разброс LUFS (3 сек.)",
                        f"{audio_data['short_term_lufs_variance']:.2f} дБ²"
                        if audio_data["short_term_lufs_variance"] is not None
                        else "Недостаточно длины",
                    ),
                ],
                key_prefix="master",
                readonly_mode=readonly_mode,
            )

        if audio_data.get("segment_analyses"):
            with st.expander("Метрики по сегментам"):
                for segment in audio_data["segment_analyses"]:
                    st.markdown(
                        f"**{segment['name']} "
                        f"({segment['start']:g}–{segment['end']:g} сек.)**"
                    )
                    segment_sources = (
                        (
                            ("Бит", segment["beat"]),
                            ("Вокал", segment["vocal"]),
                        )
                        if "beat" in segment and "vocal" in segment
                        else (("", segment),)
                    )
                    for source_name, metrics in segment_sources:
                        if source_name:
                            st.caption(source_name)
                        peaks = ", ".join(
                            f"{frequency:.0f} Гц"
                            for frequency, _ in metrics["top_peaks"]
                        ) or "не обнаружены"
                        _render_metric_grid(
                            [
                                ("Топ-3 пика", peaks),
                                (
                                    "Громкость (LUFS)",
                                    f"{metrics['loudness']:.1f}",
                                ),
                                (
                                    "Пиковый LUFS",
                                    f"{metrics.get('max_short_term_lufs'):.1f}"
                                    if metrics.get("max_short_term_lufs") is not None
                                    else "Недостаточно длины",
                                ),
                                (
                                    "Пиковый уровень (True Peak)",
                                    f"{metrics['true_peak_db']:.1f} dBTP",
                                ),
                                (
                                    "Crest Factor (Динамика)",
                                    f"{metrics['crest_factor']:.1f} дБ",
                                ),
                            ],
                            key_prefix=(
                                f"segment_{segment['name']}_"
                                f"{source_name or 'master'}"
                            ),
                            readonly_mode=readonly_mode,
                        )


def render_attachment_graph(
    audio_data,
    filename,
    role_label,
    previous_result=None,
):
    frequencies = audio_data["frequencies"]
    spectrum = audio_data["spectrum"]
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.plot(frequencies, spectrum, color="purple", label=role_label)
    if isinstance(previous_result, dict):
        previous_frequencies = previous_result.get("frequencies")
        previous_spectrum = previous_result.get("spectrum")
        if (
            isinstance(previous_frequencies, (list, tuple))
            and isinstance(previous_spectrum, (list, tuple))
            and len(previous_frequencies) == len(previous_spectrum)
        ):
            axis.plot(
                previous_frequencies,
                previous_spectrum,
                color="#9ca3af",
                linewidth=1.5,
                linestyle="--",
                label="Предыдущая версия",
            )
    for peak in audio_data.get("top_peaks", []):
        if (
            isinstance(peak, (list, tuple))
            and len(peak) >= 2
            and all(
                isinstance(value, (int, float))
                and math.isfinite(float(value))
                for value in peak[:2]
            )
        ):
            axis.plot(peak[0], peak[1], "ro")
    axis.set_title(filename)
    axis.set_xlabel("Частота, Гц")
    axis.set_ylabel("Уровень, дБ относительно максимума")
    axis.set_xscale("log")
    axis.set_xlim(20, 16000)
    axis.grid(True, which="both", ls="--", alpha=0.5)
    axis.legend()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def render_comparison_graph(
    master_result,
    master_name,
    reference_result,
    reference_name,
    previous_result=None,
):
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.plot(
        master_result["frequencies"],
        master_result["spectrum"],
        color="#7c3aed",
        linewidth=2,
        label=master_name,
    )
    axis.plot(
        reference_result["frequencies"],
        reference_result["spectrum"],
        color="#10b981",
        linewidth=2,
        linestyle="--",
        label=reference_name,
    )
    if isinstance(previous_result, dict):
        previous_frequencies = previous_result.get("frequencies")
        previous_spectrum = previous_result.get("spectrum")
        if (
            isinstance(previous_frequencies, (list, tuple))
            and isinstance(previous_spectrum, (list, tuple))
            and len(previous_frequencies) == len(previous_spectrum)
        ):
            axis.plot(
                previous_frequencies,
                previous_spectrum,
                color="#9ca3af",
                linewidth=1.5,
                linestyle=":",
                label="Предыдущая версия мастера",
            )
    axis.set_xlabel("Частота, Гц")
    axis.set_ylabel("Уровень, дБ относительно максимума")
    axis.set_xscale("log")
    axis.set_xlim(20, 16000)
    axis.grid(True, which="both", ls="--", alpha=0.5)
    axis.legend()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def _format_variance(audio_data):
    variance = audio_data["short_term_lufs_variance"]
    return f"{variance:.2f} дБ²" if variance is not None else "недостаточно длины"
