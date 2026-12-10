from utils.attachment_registry import analysis_profile_matches


def analyze_after_initial_session_persist(
    session_already_persisted,
    persist_session,
    analyze_profiles,
):
    session_ready = (
        True
        if session_already_persisted
        else bool(persist_session())
    )
    analyze_profiles(persist_result=session_ready)
    return session_ready


def analyze_attachment_profiles(
    sources,
    profiles,
    algorithm_version,
    segments_for_role,
    analyze,
    recover,
):
    changed = False
    for source in sources:
        file_id = source["file_id"]
        role = source["role"]
        segments = segments_for_role(role)
        previous = profiles.get(file_id)
        is_current = analysis_profile_matches(
            previous,
            file_id,
            role,
            source.get("sha256"),
            algorithm_version,
        ) and previous.get("analysis_segments") == segments
        if is_current:
            continue

        profile = {
            "file_id": file_id,
            "filename": source["filename"],
            "role": role,
            "sha256": source.get("sha256"),
            "algorithm_version": algorithm_version,
            "analysis_segments": segments,
            "status": "queued",
        }
        profiles[file_id] = profile
        try:
            if source.get("error"):
                raise ValueError(source["error"])
            profile["status"] = "analyzing"
            result = recover(source, segments)
            if result is None:
                result = analyze(source, segments)
        except (ValueError, OSError) as error:
            profile["status"] = "failed"
            profile["error"] = str(error)
        else:
            profile["status"] = "completed"
            profile["result"] = result
        changed = True
    return changed
