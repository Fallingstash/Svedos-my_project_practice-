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


def metric_units_for(metrics):
    return {
        field: _METRIC_UNITS[field]
        for field in metrics
        if field in _METRIC_UNITS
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
    reference_data=None,
    reference_file=None,
    attachment_profiles=None,
):
    def source_metrics(data, file_info, role):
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
        digest = file_info.get("sha256", "")
        file_id = file_info.get("file_id")
        if not file_id and isinstance(digest, str):
            file_id = digest[:16]
        return {
            "file_name": file_info["name"],
            "file_id": file_id,
            "role": role,
            "algorithm_version": algorithm_version,
            "metric_units": metric_units_for(metrics),
            "analysis_status": "completed",
            "metrics": metrics,
        }

    if stem_data:
        sources = {
            role: source_metrics(stem_data[role], source_files[role], role)
            for role in ("beat", "vocal")
            if role in stem_data and role in source_files
        }
    elif (
        isinstance(audio_data, dict)
        and isinstance(source_files, dict)
        and "master" in source_files
    ):
        sources = {
            "master": source_metrics(
                audio_data,
                source_files["master"],
                "master",
            )
        }
    else:
        sources = {}

    if isinstance(reference_data, dict):
        sources["reference"] = source_metrics(
            reference_data,
            reference_file or {
                "name": "Референс",
                "sha256": "",
            },
            "reference",
        )

    profiles = []
    seen_file_ids = set()
    for role, source in sources.items():
        file_id = source.get("file_id")
        if file_id is not None:
            seen_file_ids.add(file_id)
        profiles.append(
            {
                "file_id": file_id,
                "filename": source.get("file_name"),
                "role": role,
                "algorithm_version": algorithm_version,
                "metric_units": source.get("metric_units", {}),
                "metrics": source.get("metrics", {}),
                "analysis_status": source.get(
                    "analysis_status",
                    "completed",
                ),
            }
        )

    for profile in (attachment_profiles or {}).values():
        if not isinstance(profile, dict):
            continue
        file_id = profile.get("file_id")
        if file_id in seen_file_ids:
            continue
        role = profile.get("role", "unknown")
        result = profile.get("result")
        metrics = profile.get("metrics")
        if isinstance(result, dict):
            safe_metrics = _json_safe(
                {
                    field: result[field]
                    for field in _METRIC_FIELDS
                    if field in result and result[field] is not None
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
        if not isinstance(metrics, dict):
            metrics = {}
        profile_version = profile.get(
            "algorithm_version",
            algorithm_version,
        )
        profile_units = metric_units_for(metrics)
        profiles.append(
            {
                "file_id": file_id,
                "filename": profile.get("filename"),
                "role": role,
                "algorithm_version": profile_version,
                "metric_units": profile_units,
                "metrics": metrics,
                "analysis_status": profile.get(
                    "status",
                    "pending",
                ),
                **(
                    {"error": profile["error"]}
                    if profile.get("error")
                    else {}
                ),
            }
        )
        source_key = role
        if source_key in sources:
            source_key = f"{role}:{file_id or len(sources)}"
        sources[source_key] = {
            "file_name": profile.get("filename") or "файл без имени",
            "file_id": file_id,
            "role": role,
            "algorithm_version": profile_version,
            "metric_units": profile_units,
            "analysis_status": profile.get("status", "pending"),
            "metrics": metrics,
            **(
                {"error": profile["error"]}
                if profile.get("error")
                else {}
            ),
        }
        if profile.get("status") == "completed" and file_id is not None:
            seen_file_ids.add(file_id)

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
            "profiles": profiles,
        }
    )


def build_active_attachment_context(
    attachment_profiles,
    analysis_mode,
    algorithm_version,
    base_context=None,
    registered_attachment_ids=(),
):
    context_profiles = {
        file_id: {
            **profile,
            "role": (
                "master"
                if profile.get("role") == "track"
                else profile.get("role", "unknown")
            ),
        }
        for file_id, profile in (attachment_profiles or {}).items()
        if isinstance(profile, dict)
    }
    context = build_structured_analysis_metrics(
        None,
        None,
        {},
        analysis_mode,
        algorithm_version,
        attachment_profiles=context_profiles,
    )
    if not isinstance(base_context, dict):
        return context

    registered_ids = set(registered_attachment_ids)
    base_profiles = base_context.get("profiles")
    if not isinstance(base_profiles, list):
        base_profiles = []
    legacy_profiles = [
        _json_safe(profile)
        for profile in base_profiles
        if (
            isinstance(profile, dict)
            and profile.get("file_id") not in registered_ids
        )
    ]
    if legacy_profiles:
        context["profiles"] = legacy_profiles + context["profiles"]

    base_sources = base_context.get("sources")
    if not isinstance(base_sources, dict):
        base_sources = {}
    legacy_sources = {
        key: _json_safe(source)
        for key, source in base_sources.items()
        if (
            isinstance(source, dict)
            and source.get("file_id") not in registered_ids
        )
    }
    if legacy_sources:
        context["sources"] = {
            **legacy_sources,
            **context["sources"],
        }

    base_units = base_context.get("metric_units")
    if isinstance(base_units, dict):
        context["metric_units"] = {
            **base_units,
            **context["metric_units"],
        }
    return context
