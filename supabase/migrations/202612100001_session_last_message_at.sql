alter table public.sessions
  add column if not exists last_message_at timestamptz;

update public.sessions
set last_message_at = case
  when exists (
    select 1
    from jsonb_array_elements(
      coalesce(chat_history_json, '[]'::jsonb)
    ) as entries(message)
    where entries.message ->> 'role' in ('user', 'assistant')
      and coalesce(entries.message ->> '_svedos_welcome', 'false') <> 'true'
  ) then updated_at
  else created_at
end
where last_message_at is null;

alter table public.sessions
  alter column last_message_at set default now(),
  alter column last_message_at set not null;

create index if not exists idx_sessions_owner_last_message
  on public.sessions (user_id, last_message_at desc, id desc);
