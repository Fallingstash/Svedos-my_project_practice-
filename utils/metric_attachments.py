from copy import deepcopy


_ATTACHED_METRIC_FIELDS = {
    "Топ-3 пика": "top_peaks",
    "Громкость (LUFS)": "loudness",
    "Пиковый LUFS": "max_short_term_lufs",
    "Пиковый уровень (dBFS)": "max_peak_db",
    "Пиковый уровень (True Peak)": "true_peak_db",
    "Фазовая корреляция": "phase_correlation",
    "Спектральный центроид": "spectralcentroid",
    "Crest Factor (Динамика)": "crest_factor",
    "Стерео-ширина": "stereo_width_pct",
    "PLR": "plr",
    "Разброс LUFS (3 сек.)": "short_term_lufs_variance",
}


def build_metric_attachment_snapshot(dsp_context, selected_metrics):
    selected = list(dict.fromkeys(selected_metrics or []))
    selected_fields = {
        _ATTACHED_METRIC_FIELDS[label]: label
        for label in selected
        if label in _ATTACHED_METRIC_FIELDS
    }
    if not isinstance(dsp_context, dict) or not selected_fields:
        return {
            "analysis_algorithm_version": None,
            "analysis_mode": None,
            "selected_metrics": selected,
            "metric_units": {},
            "sources": {},
        }

    units = dsp_context.get("metric_units", {})
    sources = {}
    for role, source in dsp_context.get("sources", {}).items():
        if not isinstance(source, dict):
            continue
        source_metrics = source.get("metrics")
        if not isinstance(source_metrics, dict):
            continue
        metrics = {
            field: deepcopy(source_metrics[field])
            for field in selected_fields
            if field in source_metrics
        }
        source_snapshot = {
            "file_name": source.get("file_name"),
            "file_id": source.get("file_id"),
            "metrics": metrics,
        }
        if "segment_analyses" in source_metrics:
            segment_rows = []
            for segment in source_metrics["segment_analyses"]:
                if not isinstance(segment, dict):
                    continue
                selected_segment = {
                    field: deepcopy(segment[field])
                    for field in selected_fields
                    if field in segment
                }
                if selected_segment:
                    segment_rows.append(
                        {
                            "name": segment.get("name"),
                            "start": segment.get("start"),
                            "end": segment.get("end"),
                            **selected_segment,
                        }
                    )
            if segment_rows:
                source_snapshot["segment_analyses"] = segment_rows
        sources[role] = source_snapshot

    included_fields = {
        field
        for source in sources.values()
        for field in source["metrics"]
    }
    return {
        "analysis_algorithm_version": dsp_context.get(
            "analysis_algorithm_version"
        ),
        "analysis_mode": dsp_context.get("analysis_mode"),
        "selected_metrics": selected,
        "metric_units": {
            field: units[field]
            for field in included_fields
            if isinstance(units, dict) and field in units
        },
        "sources": sources,
    }
