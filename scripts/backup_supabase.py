import argparse
import mimetypes
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, unquote, urlsplit

import httpx
from dotenv import load_dotenv


BUCKET = "svedos-audio"
PAGE_SIZE = 100


def _postgres_environment(connection_url):
    parsed = urlsplit(connection_url)
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("SUPABASEDBURL должен быть PostgreSQL URI.")
    if not parsed.hostname or not parsed.username or not parsed.path.strip("/"):
        raise ValueError("SUPABASEDBURL неполный.")

    query = parse_qs(parsed.query)
    environment = os.environ.copy()
    environment.update(
        {
            "PGHOST": parsed.hostname,
            "PGPORT": str(parsed.port or 5432),
            "PGUSER": unquote(parsed.username),
            "PGPASSWORD": unquote(parsed.password or ""),
            "PGDATABASE": unquote(parsed.path.lstrip("/")),
            "PGSSLMODE": query.get("sslmode", ["require"])[0],
            "PGCONNECT_TIMEOUT": "15",
        }
    )
    return environment


def _dump_database(connection_url, destination):
    pg_dump = shutil.which("pg_dump")
    if not pg_dump:
        raise RuntimeError(
            "pg_dump не найден. Установите PostgreSQL client tools и повторите."
        )
    result = subprocess.run(
        [
            pg_dump,
            "--format=custom",
            "--no-owner",
            "--no-acl",
            "--schema=public",
            "--file",
            str(destination),
        ],
        env=_postgres_environment(connection_url),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            "pg_dump завершился с ошибкой. Проверьте адрес БД, права, "
            "сетевой доступ и SSL; подробный вывод намеренно не печатается."
        )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("pg_dump не создал непустой файл резервной копии.")


def _storage_headers(service_key):
    return {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
    }


def _list_storage_page(client, base_url, headers, prefix, offset):
    response = client.post(
        f"{base_url}/storage/v1/object/list/{BUCKET}",
        headers=headers,
        json={
            "prefix": prefix,
            "limit": PAGE_SIZE,
            "offset": offset,
            "sortBy": {"column": "name", "order": "asc"},
        },
    )
    response.raise_for_status()
    entries = response.json()
    if not isinstance(entries, list):
        raise RuntimeError("Supabase Storage вернул неожиданный список объектов.")
    return entries


def _safe_audio_path(audio_root, object_key):
    relative_path = PurePosixPath(object_key)
    if (
        relative_path.is_absolute()
        or not relative_path.parts
        or any(part in {"", ".", ".."} for part in relative_path.parts)
    ):
        raise RuntimeError("В Storage обнаружен небезопасный object key.")
    destination = audio_root.joinpath(*relative_path.parts)
    if audio_root.resolve() not in destination.resolve().parents:
        raise RuntimeError("Object key выходит за пределы каталога экспорта.")
    return destination


def _export_storage(client, base_url, service_key, audio_root):
    headers = _storage_headers(service_key)
    pending_prefixes = [("", 0)]
    exported_count = 0
    with httpx.Client(timeout=60.0) as download_client:
        while pending_prefixes:
            prefix, depth = pending_prefixes.pop()
            if depth > 64:
                raise RuntimeError("В Storage обнаружена чрезмерная глубина папок.")
            offset = 0
            while True:
                entries = _list_storage_page(
                    client,
                    base_url,
                    headers,
                    prefix,
                    offset,
                )
                for entry in entries:
                    name = entry.get("name")
                    if not isinstance(name, str) or not name:
                        raise RuntimeError(
                            "Supabase Storage вернул объект без имени."
                        )
                    object_key = f"{prefix}{name}"
                    if entry.get("id") is None:
                        pending_prefixes.append((f"{object_key}/", depth + 1))
                        continue

                    destination = _safe_audio_path(audio_root, object_key)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    url = (
                        f"{base_url}/storage/v1/object/{BUCKET}/"
                        f"{quote(object_key, safe='/')}"
                    )
                    try:
                        with download_client.stream(
                            "GET",
                            url,
                            headers=headers,
                        ) as response:
                            response.raise_for_status()
                            with destination.open("xb") as target:
                                for chunk in response.iter_bytes(64 * 1024):
                                    target.write(chunk)
                    except (httpx.HTTPError, OSError):
                        destination.unlink(missing_ok=True)
                        raise RuntimeError(
                            "Не удалось полностью экспортировать аудио из "
                            "Supabase Storage; эта копия неполная."
                        ) from None
                    exported_count += 1
                if len(entries) < PAGE_SIZE:
                    break
                offset += PAGE_SIZE
    return exported_count


def _restore_database(connection_url, source):
    pg_restore = shutil.which("pg_restore")
    if not pg_restore:
        raise RuntimeError(
            "pg_restore не найден. Установите PostgreSQL client tools."
        )
    environment = _postgres_environment(connection_url)
    result = subprocess.run(
        [
            pg_restore,
            "--exit-on-error",
            "--no-owner",
            "--no-acl",
            "--dbname",
            environment["PGDATABASE"],
            str(source),
        ],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            "pg_restore завершился с ошибкой. Восстанавливайте только в "
            "пустую базу; подробный вывод намеренно не печатается."
        )


def _restore_audio(client, base_url, service_key, audio_root):
    if not audio_root.is_dir():
        raise RuntimeError("В резервной копии нет каталога audio.")
    headers = _storage_headers(service_key)
    restored_count = 0
    with httpx.Client(timeout=60.0) as upload_client:
        for source in audio_root.rglob("*"):
            if source.is_symlink():
                raise RuntimeError("В аудиокопии обнаружена символическая ссылка.")
            if not source.is_file():
                continue
            resolved_source = source.resolve()
            if audio_root.resolve() not in resolved_source.parents:
                raise RuntimeError("Файл аудиокопии выходит за пределы каталога.")
            object_key = source.relative_to(audio_root).as_posix()
            _safe_audio_path(audio_root, object_key)
            url = (
                f"{base_url}/storage/v1/object/{BUCKET}/"
                f"{quote(object_key, safe='/')}"
            )
            upload_headers = {
                **headers,
                "Content-Type": (
                    mimetypes.guess_type(object_key)[0]
                    or "application/octet-stream"
                ),
                "x-upsert": "true",
            }
            try:
                with source.open("rb") as audio_file:
                    response = upload_client.put(
                        url,
                        headers=upload_headers,
                        content=audio_file,
                    )
                response.raise_for_status()
            except (httpx.HTTPError, OSError):
                raise RuntimeError(
                    "Не удалось полностью восстановить аудио в Supabase "
                    "Storage; проверьте bucket и повторите восстановление."
                ) from None
            restored_count += 1
    return restored_count


def _ensure_private_bucket(client, base_url, service_key):
    headers = _storage_headers(service_key)
    bucket_url = f"{base_url}/storage/v1/bucket/{BUCKET}"
    response = client.get(bucket_url, headers=headers)
    if response.status_code == 404:
        response = client.post(
            f"{base_url}/storage/v1/bucket",
            headers=headers,
            json={
                "id": BUCKET,
                "name": BUCKET,
                "public": False,
                "file_size_limit": 104857600,
            },
        )
        response.raise_for_status()
        return
    response.raise_for_status()
    bucket = response.json()
    if bucket.get("public") is not False:
        raise RuntimeError(
            "Bucket svedos-audio в целевом проекте должен быть приватным."
        )


def restore_backup(source_directory):
    load_dotenv()
    connection_url = os.environ.get("SUPABASEDBURL")
    project_url = os.environ.get("SUPABASE_URL")
    service_key = os.environ.get("SUPABASESERVICEROLE_KEY")
    missing = [
        name
        for name, value in (
            ("SUPABASEDBURL", connection_url),
            ("SUPABASE_URL", project_url),
            ("SUPABASESERVICEROLE_KEY", service_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Не заданы переменные окружения: " + ", ".join(missing)
        )
    database_dump = source_directory / "database.dump"
    audio_root = source_directory / "audio"
    if not database_dump.is_file():
        raise RuntimeError("В каталоге резервной копии нет database.dump.")

    _restore_database(connection_url, database_dump)
    with httpx.Client(timeout=60.0) as client:
        _ensure_private_bucket(
            client,
            project_url.rstrip("/"),
            service_key,
        )
        audio_count = _restore_audio(
            client,
            project_url.rstrip("/"),
            service_key,
            audio_root,
        )
    return audio_count


def create_backup(output_directory):
    load_dotenv()
    connection_url = os.environ.get("SUPABASEDBURL")
    project_url = os.environ.get("SUPABASE_URL")
    service_key = os.environ.get("SUPABASESERVICEROLE_KEY")
    missing = [
        name
        for name, value in (
            ("SUPABASEDBURL", connection_url),
            ("SUPABASE_URL", project_url),
            ("SUPABASESERVICEROLE_KEY", service_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Не заданы переменные окружения: " + ", ".join(missing)
        )

    project_url = project_url.rstrip("/")
    backup_name = datetime.now(timezone.utc).strftime(
        "ownflow-%Y%m%dT%H%M%SZ"
    )
    backup_directory = output_directory / backup_name
    backup_directory.mkdir(parents=True, exist_ok=False)
    audio_root = backup_directory / "audio"
    audio_root.mkdir()

    _dump_database(connection_url, backup_directory / "database.dump")
    with httpx.Client(timeout=60.0) as client:
        audio_count = _export_storage(
            client,
            project_url,
            service_key,
            audio_root,
        )
    return backup_directory, audio_count


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Создать резервную копию PostgreSQL и Storage OwnFlow или "
            "восстановить её в пустой проект."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("backups"),
        help="Каталог для резервной копии (по умолчанию: backups).",
    )
    parser.add_argument(
        "--restore-from",
        type=Path,
        help="Каталог ранее созданной копии; целевая база должна быть пустой.",
    )
    arguments = parser.parse_args()
    try:
        if arguments.restore_from:
            audio_count = restore_backup(
                arguments.restore_from.expanduser().resolve()
            )
            print(f"Восстановление завершено. Аудиофайлов: {audio_count}")
            return 0
        backup_directory, audio_count = create_backup(
            arguments.output_dir.expanduser().resolve()
        )
    except (OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
        print(f"Резервная копия не завершена: {error}", file=sys.stderr)
        return 1

    print(f"База данных и аудио сохранены в: {backup_directory}")
    print(f"Экспортировано аудиофайлов: {audio_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
