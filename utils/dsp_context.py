import math


_METRIC_FIELDS = (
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
    "top_peaks",
    "frequency_bands_db",
    "segment_analyses",
)

_METRIC_UNITS = {
    "loudness": "LUFS-I",
    "max_short_term_lufs": "LUFS, максимум 3-секундного окна",
    "rms_dbfs": "dBFS",
    "max_peak_db": "dBFS, sample peak",
    "true_peak_db": "dBTP, 4x oversampling estimate",
    "crest_factor": "dB, sample peak minus RMS",
    "plr": "dB, true peak minus integrated LUFS",
    "stereo_width_pct": "%, side RMS / mid RMS x 100",
    "stereo_width_db": "dB, side RMS / mid RMS",
    "phase_correlation": "Pearson correlation coefficient, range -1..1",
    "spectralcentroid": "Hz",
    "short_term_lufs_variance": (
        "dB², variance across measured 3-second windows"
    ),
    "top_peaks": (
        "frequency in Hz; peak level in dB relative to "
        "the maximum normalized spectrum"
    ),
    "frequency_bands_db": (
        "mean absolute spectrum level in dB for each stated band"
    ),
    "segment_analyses": "measured values use units listed for each metric",
}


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


def build_structured_analysis_metrics(
    audio_data,
    stem_data,
    source_files,
    analysis_mode,
    algorithm_version,
):
    def source_metrics(data, file_info):
        safe_metrics = _json_safe(
            {
                field: data[field]
                for field in _METRIC_FIELDS
                if field in data and data[field] is not None
            }
        )
        metrics = {
            field: value
            for field, value in safe_metrics.items()
            if value is not None
            and not (
                isinstance(value, (dict, list, tuple))
                and not value
            )
        }
        return {
            "file_name": file_info["name"],
            "file_id": file_info["sha256"][:16],
            "metrics": metrics,
        }

    if stem_data:
        sources = {
            role: source_metrics(stem_data[role], source_files[role])
            for role in ("beat", "vocal")
        }
    else:
        sources = {
            "master": source_metrics(audio_data, source_files["master"])
        }

    present_fields = {
        key
        for source in sources.values()
        for key in source["metrics"]
    }
    return _json_safe(
        {
            "analysis_algorithm_version": algorithm_version,
            "analysis_mode": analysis_mode,
            "metric_units": {
                key: value
                for key, value in _METRIC_UNITS.items()
                if key in present_fields
            },
            "sources": sources,
        }
    )
