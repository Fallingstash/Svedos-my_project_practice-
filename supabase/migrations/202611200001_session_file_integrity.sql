alter table public.session_files
  add column if not exists sha256 text,
  add column if not exists processing_status text not null default 'unknown';

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'session_files_sha256_format'
      and conrelid = 'public.session_files'::regclass
  ) then
    alter table public.session_files
      add constraint session_files_sha256_format
      check (sha256 is null or sha256 ~ '^[0-9a-f]{64}$');
  end if;

  if not exists (
    select 1
    from pg_constraint
    where conname = 'session_files_processing_status'
      and conrelid = 'public.session_files'::regclass
  ) then
    alter table public.session_files
      add constraint session_files_processing_status
      check (processing_status in ('unknown', 'uploaded', 'analyzed', 'failed'));
  end if;
end
$$;

alter table public.sessions enable row level security;
alter table public.session_files enable row level security;
alter table public.message_feedback enable row level security;
alter table public.request_rate_limits enable row level security;
alter table public.ai_request_logs enable row level security;
