import json
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from utils.config import OWNFLOW_WELCOME_MESSAGE, get_server_secret
from utils.session_store import (
    create_share_token,
    delete_session,
    list_sessions,
    rename_session,
    revoke_share_token,
)
from utils.timing import timed


def _session_label(session):
    name = session["display_name"] or session["track_name"]
    try:
        created_at = datetime.fromisoformat(session["created_at"])
    except (TypeError, ValueError):
        return f"{name} · дата неизвестна"
    return f"{name} · {created_at.strftime('%d.%m.%Y %H:%M')}"


def _activate_session(session_id):
    st.session_state.session_delete_confirmation_id = None
    st.session_state.session_rename_id = None
    st.session_state.session_share_confirmation_id = None
    st.session_state.session_share_revoke_confirmation_id = None
    st.session_state.session_share_copy_request_id = None
    st.session_state.recovery_mode = False
    st.session_state.recovery_token = None
    st.session_state.pendingai_request = False
    st.session_state.pendingai_payload = None
    st.session_state.pendingai_error = None
    st.session_state.pending_chat_attachments = []
    st.session_state.pending_chat_attachment_drafts = []
    st.session_state.chat_upload_generation += 1
    st.query_params["sessionid"] = session_id
    st.rerun()


def _start_new_session():
    for parameter in ("sessionid", "restore", "share"):
        if parameter in st.query_params:
            del st.query_params[parameter]
    temporary_directory = st.session_state.get("audio_temp_dir")
    if temporary_directory is not None:
        try:
            temporary_directory.cleanup()
        except OSError as error:
            st.warning(f"Временные файлы аудио не удалось очистить: {error}")
    defaults = {
        "analyzed": False,
        "chat_history": [
            {
                "role": "assistant",
                "content": OWNFLOW_WELCOME_MESSAGE,
                "_svedos_welcome": True,
            }
        ],
        "attachedmetrics": [],
        "old_spectrum": None,
        "old_frequencies": None,
        "segments": [],
        "genre": "Рэп",
        "vibe_description": "",
        "session_vibe_input": None,
        "onboarding_vibe_input": "",
        "file_path": "",
        "ref_path": None,
        "beat_path": None,
        "vocal_path": None,
        "analysis_mode": "master",
        "analysis_mode_selector": "master",
        "view_mode": "chat",
        "session_id": None,
        "track_name": "",
        "display_name": "",
        "session_created_at": None,
        "session_save_pending": False,
        "session_save_error": None,
        "pendingai_request": False,
        "pendingai_payload": None,
        "pendingai_error": None,
        "pending_chat_attachments": [],
        "pending_chat_attachment_drafts": [],
        "onboarding_action": None,
        "session_delete_confirmation_id": None,
        "session_list_offset": 0,
        "session_rename_id": None,
        "session_share_confirmation_id": None,
        "session_share_revoke_confirmation_id": None,
        "session_share_copy_request_id": None,
        "chat_upload_generation": 0,
        "recovery_mode": False,
        "recovery_token": None,
        "readonly_mode": False,
        "share_token": None,
        "share_link": None,
        "file_refs": {},
        "file_metadata": [],
        "analysis_data": None,
        "attachment_analysis_profiles": {},
        "active_attachment_ids": [],
        "context_summary": "",
        "context_summary_message_count": 0,
        "audio_runtime_cache": {},
        "audio_temp_dir": None,
        "intent_memory": {},
        "file_roles": {},
        "attachment_registry": [],
        "pending_chat_attachments": [],
    }
    for key, value in defaults.items():
        st.session_state[key] = (
            value.copy() if isinstance(value, (list, dict)) else value
        )
    st.session_state.chat_upload_generation += 1
    st.rerun()


def startnew_session():
    _start_new_session()


def _render_clipboard_component(link, attempt_automatically):
    link_literal = json.dumps(link).replace("<", "\\u003c")
    auto_copy = "true" if attempt_automatically else "false"
    components.html(
        f"""
        <div style="font: 14px sans-serif; color: #e8e8e8;">
          <div id="copy-status" role="status" style="margin-bottom: 6px;">
            {'Копирую ссылку…' if attempt_automatically else 'Ссылка готова.'}
          </div>
          <textarea id="share-link" readonly
            style="box-sizing: border-box; width: 100%; height: 28px;
                   resize: none; font: 12px monospace;"></textarea>
          <button id="copy-link" type="button"
            style="margin-top: 5px; padding: 4px 8px; cursor: pointer;">
            Скопировать
          </button>
        </div>
        <script>
          const link = {link_literal};
          const shouldCopy = {auto_copy};
          const field = document.getElementById("share-link");
          const status = document.getElementById("copy-status");
          field.value = link;
          async function copyLink() {{
            try {{
              if (!navigator.clipboard || !navigator.clipboard.writeText) {{
                throw new Error("clipboard unavailable");
              }}
              await navigator.clipboard.writeText(link);
              status.textContent = "Ссылка скопирована.";
            }} catch (error) {{
              status.textContent =
                "Не удалось скопировать автоматически. Используйте кнопку "
                + "или скопируйте ссылку из поля выше.";
            }}
          }}
          document.getElementById("copy-link").addEventListener(
            "click", copyLink
          );
          if (shouldCopy) copyLink();
        </script>
        """,
        height=92,
        scrolling=False,
    )


@st.fragment
@timed("session_list_render")
def _render_session_list(page_size=50):
    page_offset = st.session_state.session_list_offset
    try:
        sessions = list_sessions(
            st.session_state.user_id,
            limit=page_size + 1,
            offset=page_offset,
        )
    except (RuntimeError, OSError, ValueError) as error:
        st.error(f"Не удалось загрузить список сессий: {error}")
        return

    if not sessions:
        st.caption("Сохранённых сессий пока нет.")
        return

    for session in sessions[:page_size]:
        session_id = session["id"]
        session_name = session["display_name"] or session["track_name"]
        links = st.session_state.setdefault("session_share_links", {})
        if not isinstance(links, dict):
            links = {}
            st.session_state.session_share_links = links
        if not session.get("share_enabled"):
            links.pop(session_id, None)

        with st.container(key=f"session_row_{session_id}"):
            is_active = session_id == st.session_state.session_id
            label_col, menu_col = st.columns([0.84, 0.16], gap="small")
            if label_col.button(
                f"{'📍 ' if is_active else ''}{session_name}",
                key=f"open_session_{session_id}",
                type="secondary",
                help=_session_label(session),
                use_container_width=True,
            ):
                _activate_session(session_id)

            with menu_col.popover(
                "Действия с сессией",
                help="Действия с сессией",
                use_container_width=True,
                key=f"session_actions_{session_id}",
            ):
                if st.button(
                    "Переименовать",
                    key=f"rename_session_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.session_rename_id = session_id
                    st.rerun(scope="fragment")

                if session_id in links:
                    if st.button(
                        "Скопировать ссылку",
                        key=f"copy_session_link_{session_id}",
                        use_container_width=True,
                    ):
                        st.session_state.session_share_copy_request_id = (
                            session_id
                        )
                        st.rerun(scope="fragment")
                elif session.get("share_enabled"):
                    st.warning(
                        "Ссылка уже активна, но хранилище сохраняет только "
                        "хеш токена. В этом браузере её нельзя восстановить. "
                        "Чтобы выдать новую ссылку, сначала отзовите старую."
                    )
                    if st.button(
                        "Отозвать ссылку",
                        key=f"request_revoke_session_link_{session_id}",
                        use_container_width=True,
                    ):
                        st.session_state.session_share_revoke_confirmation_id = (
                            session_id
                        )
                        st.rerun(scope="fragment")
                elif st.button(
                    "Создать ссылку",
                    key=f"request_share_session_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.session_share_confirmation_id = session_id
                    st.rerun(scope="fragment")

                if st.button(
                    "Удалить",
                    key=f"request_delete_session_{session_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    st.session_state.session_delete_confirmation_id = session_id
                    st.rerun(scope="fragment")

            if st.session_state.get("session_rename_id") == session_id:
                with st.form(key=f"rename_session_form_{session_id}"):
                    edited_name = st.text_input(
                        "Новое название",
                        value=session_name,
                        key=f"rename_session_name_{session_id}",
                    )
                    save_name_clicked = st.form_submit_button("Сохранить")
                    cancel_rename_clicked = st.form_submit_button("Отмена")
                if save_name_clicked:
                    try:
                        rename_session(
                            session_id,
                            st.session_state.user_id,
                            edited_name,
                        )
                    except (ValueError, RuntimeError) as error:
                        st.error(str(error))
                    else:
                        if session_id == st.session_state.session_id:
                            st.session_state.display_name = edited_name.strip()
                        st.session_state.session_rename_id = None
                        st.rerun(scope="fragment")
                elif cancel_rename_clicked:
                    st.session_state.session_rename_id = None
                    st.rerun(scope="fragment")

            if (
                st.session_state.get("session_share_confirmation_id")
                == session_id
            ):
                st.warning(
                    "Любой обладатель ссылки сможет просматривать чат, "
                    "метрики, графики и загруженное аудио этой сессии."
                )
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "Создать ссылку",
                    key=f"confirm_share_session_{session_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    if session.get("share_enabled"):
                        st.error(
                            "Для этой сессии уже есть активная ссылка. "
                            "Сначала отзовите её."
                        )
                    else:
                        app_base_url = get_server_secret("APPBASEURL")
                        if not app_base_url:
                            st.error(
                                "APPBASEURL не настроен. Сначала задайте "
                                "публичный адрес приложения."
                            )
                        else:
                            try:
                                token = create_share_token(
                                    session_id,
                                    st.session_state.user_id,
                                )
                            except (ValueError, RuntimeError) as error:
                                st.error(str(error))
                            else:
                                links[session_id] = (
                                    f"{app_base_url.rstrip('/')}/?share={token}"
                                )
                                session["share_enabled"] = True
                                st.session_state.session_share_confirmation_id = (
                                    None
                                )
                                st.session_state.session_share_copy_request_id = (
                                    session_id
                                )
                                st.rerun(scope="fragment")
                if cancel_col.button(
                    "Отмена",
                    key=f"cancel_share_session_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.session_share_confirmation_id = None
                    st.rerun(scope="fragment")

            if (
                st.session_state.get("session_share_revoke_confirmation_id")
                == session_id
            ):
                st.warning(
                    "Отзыв отключит все существующие ссылки на эту сессию."
                )
                revoke_col, cancel_col = st.columns(2)
                if revoke_col.button(
                    "Отозвать",
                    key=f"confirm_revoke_session_link_{session_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        revoke_share_token(
                            session_id,
                            st.session_state.user_id,
                        )
                    except (ValueError, RuntimeError) as error:
                        st.error(str(error))
                    else:
                        links.pop(session_id, None)
                        session["share_enabled"] = False
                        st.session_state.session_share_revoke_confirmation_id = (
                            None
                        )
                        st.rerun(scope="fragment")
                if cancel_col.button(
                    "Не отзывать",
                    key=f"cancel_revoke_session_link_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.session_share_revoke_confirmation_id = None
                    st.rerun(scope="fragment")

            if st.session_state.get("session_delete_confirmation_id") == session_id:
                st.warning(
                    f"Удалить диалог «{session_name}»? "
                    "Это действие нельзя отменить."
                )
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "Да, удалить",
                    key=f"confirm_delete_session_{session_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        delete_session(session_id, st.session_state.user_id)
                    except (ValueError, RuntimeError, OSError) as error:
                        st.error(str(error))
                    else:
                        links.pop(session_id, None)
                        st.session_state.session_delete_confirmation_id = None
                        st.session_state.session_list_offset = 0
                        if session_id == st.session_state.session_id:
                            _start_new_session()
                        st.rerun(scope="fragment")
                if cancel_col.button(
                    "Не удалять",
                    key=f"cancel_delete_session_{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.session_delete_confirmation_id = None
                    st.rerun(scope="fragment")

            if (
                st.session_state.get("session_share_copy_request_id")
                == session_id
                and session_id in links
            ):
                st.session_state.session_share_copy_request_id = None
                _render_clipboard_component(
                    links[session_id],
                    attempt_automatically=True,
                )
            elif (
                st.session_state.get("session_share_copy_request_id")
                == session_id
            ):
                st.session_state.session_share_copy_request_id = None
    if page_offset > 0 and st.button(
        "← Новее", key="session_list_previous"
    ):
        st.session_state.session_list_offset = max(
            0, page_offset - page_size
        )
        st.rerun(scope="fragment")
    if len(sessions) > page_size and st.button(
        "Старее →", key="session_list_next"
    ):
        st.session_state.session_list_offset = page_offset + page_size
        st.rerun(scope="fragment")


@timed("sidebar_render")
def render_sidebar():
    with st.sidebar:
        if st.session_state.get("readonly_mode", False):
            st.caption("Опубликованная сессия · Только просмотр")
            if st.button("Создать собственный разбор", use_container_width=True):
                _start_new_session()
            return
        defaults = {
            "session_delete_confirmation_id": None,
            "session_list_offset": 0,
            "session_rename_id": None,
            "session_share_confirmation_id": None,
            "session_share_revoke_confirmation_id": None,
            "session_share_copy_request_id": None,
            "session_share_links": {},
        }
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = (
                    value.copy() if isinstance(value, dict) else value
                )
        st.header("Мои сессии")
        if st.button("➕ Новая сессия", use_container_width=True):
            _start_new_session()

        _render_session_list()
