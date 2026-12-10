import re


FILE_ROLES = (
    "track",
    "reference",
    "vocal",
    "beat",
    "stem",
    "unknown",
)

_ROLE_PATTERNS = (
    (
        "track",
        re.compile(
            r"основн\w*\s+трек|мастер[-\s]?трек|"
            r"\b(?:мастер|master|мой трек|track)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reference",
        re.compile(
            r"\b(?:референс\w*|reference|эталон\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vocal",
        re.compile(
            r"\b(?:вокал\w*|vocal|vox|voice)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "beat",
        re.compile(
            r"\b(?:бит|beat|instrumental|инструментал\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stem",
        re.compile(
            r"\b(?:стем\w*|stem|part|отдельн\w*\s+дорожк\w*)\b",
            re.IGNORECASE,
        ),
    ),
)


def _mentioned_file_roles(text):
    mentions = []
    for role, pattern in _ROLE_PATTERNS:
        mentions.extend(
            (match.start(), role)
            for match in pattern.finditer(str(text or ""))
        )
    return [role for _, role in sorted(mentions)]


def infer_file_role(filename, question=""):
    filename_text = str(filename or "").casefold()
    question_text = str(question or "").casefold()

    question_roles = _mentioned_file_roles(question_text)
    if question_roles:
        return question_roles[0]
    if any(
        word in filename_text
        for word in (
            "reference",
            "ref.",
            "ref_",
            "ref-",
            "референс",
            "эталон",
        )
    ):
        return "reference"
    if any(
        word in filename_text
        for word in ("vocal", "vox", "voice", "вокал", "голос")
    ):
        return "vocal"
    if any(
        word in filename_text
        for word in ("beat", "бит", "instrumental", "инструментал")
    ):
        return "beat"
    if any(
        word in filename_text
        for word in ("stem", "стем", "part", "дорожка")
    ):
        return "stem"
    if any(
        word in filename_text
        for word in ("track", "master", "микс", "трек", "мастер")
    ):
        return "track"
    return "unknown"


def infer_attachment_roles(
    filenames,
    question="",
    previous_context="",
):
    filenames = list(filenames or [])
    if not filenames:
        return []

    named_roles = [
        infer_file_role(filename) for filename in filenames
    ]
    explicit_roles = _mentioned_file_roles(question)
    if not explicit_roles:
        explicit_roles = _mentioned_file_roles(previous_context)

    if (
        len(explicit_roles) == len(filenames)
        and len(set(explicit_roles)) == len(explicit_roles)
    ):
        return explicit_roles
    if len(filenames) == 1 and len(explicit_roles) == 1:
        return explicit_roles
    return named_roles


def detect_experiment_feedback(question):
    text = str(question or "").casefold()
    if re.search(r"\b(отменил|отменить|вернул|убрал)\b|отмен[а-я]* из", text):
        return "cancelled"
    if re.search(r"\b(не сработал|не помог|ухудшил|стало хуже|не понравилось)\b", text):
        return "rejected"
    if re.search(r"\b(сработал|помог|стало лучше|ожидаемый|получилось|улучшил)\b", text):
        return "accepted"
    if re.search(r"\b(применил|использовал|попробовал|настроил)\b", text):
        return "applied"
    return None


def update_intent_memory(memory, question, answer=None):
    memory = dict(memory or {})
    text = str(question or "").strip()
    if text:
        memory.setdefault("goal", text[:500])
    feedback = detect_experiment_feedback(text)
    if feedback:
        experiments = list(memory.get("experiments") or [])
        experiments.append({"feedback": feedback, "message": text[:500]})
        memory["experiments"] = experiments[-8:]
    if answer:
        memory["last_recommendation"] = str(answer)[:1200]
    return memory


def rebuild_intent_memory(chat_history):
    memory = {}
    for message in chat_history:
        if not isinstance(message, dict):
            continue
        if message.get("_svedos_welcome"):
            continue
        if message.get("role") == "user":
            memory = update_intent_memory(
                memory,
                message.get("content", ""),
            )
        elif message.get("role") == "assistant":
            memory = update_intent_memory(
                memory,
                "",
                message.get("content", ""),
            )
    return memory
