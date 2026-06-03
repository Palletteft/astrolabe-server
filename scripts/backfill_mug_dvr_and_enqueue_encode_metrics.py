#!/usr/bin/env python3
"""
对 namespace=mug 且 data_verify_report 为空的版本：
1. 从 all_configs 解析每个 subset 的行数，写入 data_verify_report[config] 的
   total_samples / dataset_total_rows（供 encode_metrics 兜底）。
2. 对每个 config 调用 enqueue_encode_metrics 写入 compass_admin_scheduled_task。

用法（在 astrolabe-server 目录）::
    uv run python scripts/backfill_mug_dvr_and_enqueue_encode_metrics.py
    uv run python scripts/backfill_mug_dvr_and_enqueue_encode_metrics.py --dry-run

入队任务的 ``env_tag`` 由 ``scheduled_task_write_env_tag()`` 决定：本机未设 ``environment`` 时
可设置 ``SCHEDULED_TASK_TARGET_ENV=test``（或 ``live``），否则将默认打 test 标签（见该函数说明）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Tuple

# 从仓库根或 astrolabe-server 子目录执行时均可找到 app
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _row_count_from_config(cfg: Dict[str, Any]) -> int:
    """与门户/上传常见结构一致：优先 config.num_rows，否则累加 splits 的 num_rows / num_examples。"""
    n = cfg.get("num_rows")
    if n is not None:
        try:
            return int(n)
        except (TypeError, ValueError):
            pass
    total = 0
    for sp in cfg.get("splits") or []:
        if not isinstance(sp, dict):
            continue
        r = sp.get("num_rows")
        if r is None:
            r = sp.get("num_examples")
        if r is not None:
            try:
                total += int(r)
            except (TypeError, ValueError):
                pass
    return total


def _select_versions_sql() -> str:
    return """
        SELECT v.id, v.repo_id, v.version_seq, v.all_configs, r.repo_name
        FROM dataset_versions_tb v
        INNER JOIN dataset_repos r ON r.id = v.repo_id
        WHERE r.namespace = 'mug'
          AND (
            v.data_verify_report IS NULL
            OR (
              JSON_TYPE(v.data_verify_report) = 'OBJECT'
              AND JSON_LENGTH(v.data_verify_report) = 0
            )
          )
        ORDER BY v.id
    """


async def _run(*, dry_run: bool) -> None:
    import pymysql

    from app.infra.config import settings
    from app.services.dataset.encode_metrics_task_runner import enqueue_encode_metrics
    from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

    conn = pymysql.connect(
        host=settings.db_host,
        port=int(settings.db_port),
        user=settings.db_user,
        password=settings.db_password,
        database=settings.db_name,
        charset=settings.db_charset or "utf8mb4",
        connect_timeout=30,
        read_timeout=120,
    )
    updated = 0
    enqueued = 0
    skipped = 0
    errors: List[str] = []

    try:
        with conn.cursor() as cur:
            cur.execute(_select_versions_sql())
            rows: List[Tuple[Any, ...]] = list(cur.fetchall())

        for vid, repo_id, version_seq, all_cfgs_raw, repo_name in rows:
            vid = int(vid)
            cfg_list = get_configs_list_from_all_configs(parse_json_field(all_cfgs_raw))
            if not cfg_list:
                skipped += 1
                errors.append(f"id={vid} mug/{repo_name}: no configs in all_configs, skip")
                continue

            dvr: Dict[str, Dict[str, int]] = {}
            for cfg in cfg_list:
                if not isinstance(cfg, dict):
                    continue
                cn = str(cfg.get("name") or "default").strip() or "default"
                n = _row_count_from_config(cfg)
                dvr[cn] = {"total_samples": n, "dataset_total_rows": n}

            if not dvr:
                skipped += 1
                errors.append(f"id={vid} mug/{repo_name}: empty dvr map, skip")
                continue

            payload = json.dumps(dvr, ensure_ascii=False)
            if dry_run:
                print(f"[dry-run] id={vid} mug/{repo_name} dvr={payload[:200]}...")
                updated += 1
                enqueued += len(dvr)
                continue

            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE dataset_versions_tb SET data_verify_report = CAST(%s AS JSON) WHERE id = %s",
                        (payload, vid),
                    )
                conn.commit()
                updated += 1
            except Exception as e:
                errors.append(f"id={vid} mug/{repo_name}: UPDATE failed: {e}")
                conn.rollback()
                continue

            for cn in dvr:
                try:
                    await enqueue_encode_metrics(vid, cn)
                    enqueued += 1
                    print(f"enqueued encode_metrics version_id={vid} config={cn} mug/{repo_name}")
                except Exception as e:
                    errors.append(f"id={vid} config={cn}: enqueue_encode_metrics failed: {e}")

        print("--- summary ---")
        print(f"rows scanned: {len(rows)}")
        print(f"data_verify_report updated: {updated}")
        print(f"enqueue_encode_metrics calls (configs): {enqueued}")
        print(f"skipped: {skipped}")
        if errors:
            print(f"errors/warnings ({len(errors)}):")
            for line in errors[:50]:
                print(" ", line)
            if len(errors) > 50:
                print(f"  ... and {len(errors) - 50} more")
    finally:
        conn.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="只打印，不写库、不入队")
    args = p.parse_args()
    # 脚本连测试库入队时显式对齐 test，避免依赖默认 test 的 warning；live 请改为 live。
    os.environ.setdefault("SCHEDULED_TASK_TARGET_ENV", "test")
    asyncio.run(_run(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
