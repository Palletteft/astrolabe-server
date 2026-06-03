#!/usr/bin/env python3
"""
Sync physical MySQL tables to match CREATE TABLE definitions in this directory.

The *.sql fragment files are the source of truth (same as astrolabe-server/scripts/migration).

Default (no arguments): report tables that are missing or whose normalized DDL differs.

Apply: --apply rebuilds mismatched tables by DROP TABLE IF EXISTS + executing the script
CREATE (after stripping full-line -- comments). This deletes all rows in those tables.

Safety:
  --apply on a table with row_count > 0 requires --allow-data-loss.
  Tables that match after normalization are left untouched.

Connection uses app Settings (override with env): DB_HOST, DB_PORT, DB_USER,
DB_PASSWORD, DB_NAME, DB_CHARSET.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pymysql
from pymysql.constants import CLIENT

# Repo root: .../astrolabe-server
ASTROLABE_ROOT = Path(__file__).resolve().parents[2]
MIGRATION_DIR = Path(__file__).resolve().parent

# Apply *.sql in dependency-safe order (same as manual apply_all ordering).
MIGRATION_ORDER = [
    "ds_compass_auth_tab.sql",
    "compass_admin_user.sql",
    "compass_ais_project.sql",
    "compass_experiments.sql",
    "compass_experiment_runs.sql",
    "compass_model_repos.sql",
    "compass_registered_models.sql",
    "compass_model_versions.sql",
    "dataset_repos.sql",
    "dataset_versions_tb.sql",
    "data_files.sql",
    "dataset_repo_download_events.sql",
    "version_upload_tasks.sql",
    "file_upload_tasks.sql",
    "compass_frameworks.sql",
    "compass_evaluate_tasks.sql",
    "compass_admin_ais_repo_mapping.sql",
    "compass_admin_ais_version_commit_mapping.sql",
    "compass_sft_stats_item.sql",
    "compass_admin_scheduled_task.sql",
]


def strip_full_line_comments(sql: str) -> str:
    out: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        if stripped:
            out.append(line)
    return "\n".join(out).strip()


def extract_create_table_name(create_sql: str) -> str | None:
    m = re.search(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`([^`]+)`",
        create_sql,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return m.group(1) if m else None


def extract_create_statement(sql_text: str) -> str | None:
    """Take CREATE TABLE … through the final semicolon (COMMENT may contain ';')."""
    body = strip_full_line_comments(sql_text)
    if not body:
        return None
    idx = body.upper().find("CREATE TABLE")
    if idx < 0:
        return None
    stmt = body[idx:].strip()
    if ";" not in stmt:
        return None
    stmt = stmt[: stmt.rfind(";") + 1]
    if "ENGINE=" not in stmt.upper():
        return None
    return stmt.strip()


def normalize_ddl(ddl: str) -> str:
    """Normalize for comparison (not for execution)."""
    t = ddl.strip()
    t = re.sub(r"/\*![0-9]+\s?", "", t)
    t = re.sub(r"\*/", "", t)
    t = re.sub(r"\s+", " ", t)
    # SHOW CREATE TABLE often adds CHARACTER SET utf8mb4 COLLATE …; fragments may omit COLLATE.
    t = re.sub(
        r"\s+CHARACTER\s+SET\s+utf8mb4\s+COLLATE\s+utf8mb4_general_ci\b",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\s+COLLATE\s+utf8mb4_general_ci\b", "", t, flags=re.IGNORECASE)
    # SHOW CREATE may quote pure numeric defaults (e.g. DEFAULT '0'); scripts often use DEFAULT 0.
    t = re.sub(r"DEFAULT\s+'(\d+)'", r"DEFAULT \1", t)
    # Nullable JSON/TEXT: scripts use `… NULL DEFAULT NULL`; MySQL may omit explicit NULL.
    t = re.sub(r"\bjson\s+NULL\s+DEFAULT\s+NULL\b", "json DEFAULT NULL", t, flags=re.IGNORECASE)
    t = re.sub(
        r"\b(text|mediumtext|longtext)\s+NULL\s+DEFAULT\s+NULL\b",
        r"\1 DEFAULT NULL",
        t,
        flags=re.IGNORECASE,
    )
    # MySQL often omits explicit DEFAULT NULL before COMMENT for nullable BLOB/TEXT/JSON.
    t = re.sub(
        r"\b(json|text|mediumtext|longtext)\s+DEFAULT\s+NULL\s+COMMENT",
        r"\1 COMMENT",
        t,
        flags=re.IGNORECASE,
    )
    # DATETIME(fsp): MySQL SHOW may append fractional zeros (.000) not present in migration files.
    t = re.sub(
        r"'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d{1,6}'",
        r"'\1'",
        t,
    )
    t = re.sub(r"AUTO_INCREMENT=\d+\b", "AUTO_INCREMENT=0", t, flags=re.IGNORECASE)
    t = re.sub(
        r"CREATE TABLE IF NOT EXISTS",
        "CREATE TABLE",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"CREATE TABLE", "CREATE TABLE", t, flags=re.IGNORECASE)
    return t.strip().rstrip(";")


def load_settings():
    sys.path.insert(0, str(ASTROLABE_ROOT))
    os.chdir(ASTROLABE_ROOT)
    from app.infra.config.config import Settings  # noqa: E402

    return Settings()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="DROP + recreate tables that differ or are missing. "
        "Default (no flag) is dry-run: only print differences.",
    )
    parser.add_argument(
        "--allow-data-loss",
        action="store_true",
        help="With --apply, allow rebuilding tables that currently contain rows.",
    )
    args = parser.parse_args()
    dry_run = not args.apply

    settings = load_settings()
    missing_files = [f for f in MIGRATION_ORDER if not (MIGRATION_DIR / f).exists()]
    if missing_files:
        print("Missing migration files:", missing_files, file=sys.stderr)
        return 2

    conn = pymysql.connect(
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_password,
        database=settings.db_name,
        charset=settings.db_charset,
        client_flag=CLIENT.MULTI_STATEMENTS,
        autocommit=True,
    )
    cur = conn.cursor()

    to_rebuild: list[tuple[str, str, int]] = []  # table, reason, rowcount

    for name in MIGRATION_ORDER:
        path = MIGRATION_DIR / name
        raw = path.read_text(encoding="utf-8")
        create_stmt = extract_create_statement(raw)
        if not create_stmt:
            print(f"SKIP {name}: could not parse CREATE TABLE", file=sys.stderr)
            continue
        table = extract_create_table_name(create_stmt)
        if not table:
            print(f"SKIP {name}: could not parse table name", file=sys.stderr)
            continue

        cur.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = %s AND table_name = %s",
            (settings.db_name, table),
        )
        exists = cur.fetchone()[0] == 1

        if not exists:
            to_rebuild.append((table, "missing", 0))
            print(f"DIFF {table} ({name}): table missing in database {settings.db_name!r}")
            continue

        cur.execute(f"SHOW CREATE TABLE `{table}`")
        row = cur.fetchone()
        if not row:
            to_rebuild.append((table, "no_show", 0))
            print(f"DIFF {table} ({name}): SHOW CREATE TABLE returned empty")
            continue
        live_ddl = row[1]
        if normalize_ddl(create_stmt) != normalize_ddl(live_ddl):
            cur.execute(f"SELECT COUNT(*) FROM `{table}`")
            nrows = int(cur.fetchone()[0])
            to_rebuild.append((table, "ddl_mismatch", nrows))
            print(
                f"DIFF {table} ({name}): DDL mismatch vs {name} "
                f"(rows={nrows}, database={settings.db_name!r})"
            )

    if dry_run:
        if not to_rebuild:
            print(f"OK: all migration tables match scripts in {settings.db_name!r}.")
        conn.close()
        return 0 if not to_rebuild else 3

    # --apply
    nonempty = [t for t, _, n in to_rebuild if n > 0]
    if nonempty and not args.allow_data_loss:
        print(
            "Refusing --apply: the following tables differ and contain rows "
            f"(re-run with --allow-data-loss to rebuild them): {nonempty}",
            file=sys.stderr,
        )
        conn.close()
        return 4

    for name in MIGRATION_ORDER:
        path = MIGRATION_DIR / name
        raw = path.read_text(encoding="utf-8")
        create_stmt = extract_create_statement(raw)
        if not create_stmt:
            continue
        table = extract_create_table_name(create_stmt)
        if not table:
            continue
        entry = next((x for x in to_rebuild if x[0] == table), None)
        if not entry:
            continue

        exec_body = strip_full_line_comments(raw)
        print(f"APPLY {table} from {name} ...")
        cur.execute(f"DROP TABLE IF EXISTS `{table}`")
        cur.execute(exec_body)
        while cur.nextset():
            pass
        print(f"OK {table}")

    conn.close()
    print(f"Done. Database={settings.db_name!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
