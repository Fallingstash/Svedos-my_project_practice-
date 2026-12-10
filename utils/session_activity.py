from datetime import datetime, timezone


def normalize_activity_timestamp(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("Некорректное время активности сессии.")

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (
        parsed.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def message_activity_signature(chat_history):
    return tuple(
        (message.get("role"), message.get("content"))
        for message in chat_history or []
        if (
            isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
            and not message.get("_svedos_welcome")
        )
    )


def last_message_activity_at(
    previous_history,
    current_history,
    previous_activity_at,
    created_at,
    now,
):
    previous_signature = message_activity_signature(previous_history)
    current_signature = message_activity_signature(current_history)
    if previous_signature != current_signature:
        timestamp = now if current_signature else created_at
    else:
        timestamp = previous_activity_at or created_at
    return normalize_activity_timestamp(timestamp)


def legacy_last_message_activity_at(chat_history, created_at, updated_at):
    timestamp = (
        updated_at
        if message_activity_signature(chat_history)
        else created_at
    )
    return normalize_activity_timestamp(timestamp)
