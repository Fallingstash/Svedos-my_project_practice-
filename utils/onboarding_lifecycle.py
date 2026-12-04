from uuid import uuid4


def begin_onboarding_action(
    state,
    create_session_id=None,
    onboarding_result=None,
):
    action = state.get("onboarding_action")
    if (
        isinstance(action, dict)
        and action.get("session_id") == state.get("session_id")
    ):
        if action.get("status") in {"preparing", "processing"}:
            action["status"] = "processing"
        return action["id"], action["session_id"], False

    action_id = str(uuid4())
    session_id = str(
        create_session_id() if create_session_id is not None else uuid4()
    )
    state["session_id"] = session_id
    state["onboarding_action"] = {
        "id": action_id,
        "session_id": session_id,
        "status": "preparing",
        "result": onboarding_result,
        "initialized": False,
    }
    return action_id, session_id, True


def finish_onboarding_action(state, action_id, queued):
    action = state.get("onboarding_action")
    if not isinstance(action, dict) or action.get("id") != action_id:
        return False
    action["status"] = "queued" if queued else "failed"
    return True
