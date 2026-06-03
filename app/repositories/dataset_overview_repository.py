"""Overview Dashboard：数据集仓库聚合（repo_source、storage_mode、repo.created_by、实验联动）。"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import and_, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.compass_ais_project import CompassAisProject
from app.infra.db.models.dataset_repo import DatasetRepo as DatasetRepoModel
from app.infra.db.models.dataset_version_tb import DatasetVersionTb as DatasetVersionTbModel
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.utils.json_utils import parse_json_field

# 冷数据：从未出现在任一 Run 的 dataset_list，且仓库/版本最后活动时间早于该天数
COLD_INACTIVE_DAYS = 90

def _sum_sft_tokens_from_report(report: Any) -> int:
    """Sum input+output tokens from sft_stats_report (all config/split keys)."""
    if not isinstance(report, dict):
        return 0
    total = 0
    for stats_dict in report.values():
        if not isinstance(stats_dict, dict):
            continue
        ts = stats_dict.get("token_stats")
        if isinstance(ts, dict):
            total += int(ts.get("total_input_tokens") or 0)
            total += int(ts.get("total_output_tokens") or 0)
    return total


def _modalities_from_cached(raw: Optional[str]) -> Set[str]:
    if raw is None:
        return set()
    s = str(raw).strip()
    if not s:
        return set()
    return {p.strip().lower() for p in s.split(",") if p.strip()}


def _modalities_from_metadata(meta: Any) -> Set[str]:
    if not isinstance(meta, dict):
        return set()
    m = meta.get("modalities")
    if isinstance(m, list):
        return {str(x).strip().lower() for x in m if str(x).strip()}
    if isinstance(m, str):
        return _modalities_from_cached(m)
    return set()


def _num_rows_from_metadata(meta: Any) -> int:
    if not isinstance(meta, dict):
        return 0
    n = meta.get("num_rows")
    if n is None:
        return 0
    try:
        return int(n)
    except (TypeError, ValueError):
        return 0


def _sum_encode_image_tokens_from_dvr(dvr: Any) -> int:
    """encode_metrics.aggregate 按 config 累加大盘 Image tokens。

    1) 若写入过 ``sum_image_token_positions``（与 mug-megatron-energon mask 逐位计数之和），直接用其值；
       与 ``avg_image_tokens * total_samples`` 在现行 aggregate 中等价。
    2) 否则用 ``sum_image_tokens``（Σ w*h/1024，仅旧/无 mask 汇总字段时）。
    3) 再否则 ``avg_image_tokens * total_samples``（极旧数据；旧版 avg 曾为按图 w*h 均值时可能不准）。
    """
    if not isinstance(dvr, dict):
        return 0
    total = 0.0
    for _cfg, bucket in dvr.items():
        if not isinstance(bucket, dict):
            continue
        em = bucket.get("encode_metrics")
        if not isinstance(em, dict):
            continue
        agg = em.get("aggregate")
        if not isinstance(agg, dict):
            continue
        if "sum_image_token_positions" in agg:
            raw = agg.get("sum_image_token_positions")
            if raw is not None:
                try:
                    total += float(raw)
                except (TypeError, ValueError):
                    pass
            continue
        sum_wh = agg.get("sum_image_tokens")
        if sum_wh is not None:
            try:
                total += float(sum_wh)
                continue
            except (TypeError, ValueError):
                pass
        avg_img = agg.get("avg_image_tokens")
        ts = agg.get("total_samples")
        if avg_img is None or ts is None:
            continue
        try:
            total += float(avg_img) * int(ts)
        except (TypeError, ValueError):
            continue
    return int(round(total))


class DatasetOverviewRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_totals(self) -> Tuple[int, int, int]:
        """total_repos, total_versions, active_repos_7d"""
        total_repos = int(
            await self.session.scalar(select(func.count(DatasetRepoModel.id))) or 0
        )
        total_versions = int(
            await self.session.scalar(select(func.count(DatasetVersionTbModel.id))) or 0
        )

        cutoff = datetime.utcnow() - timedelta(days=7)
        active_sql = text(
            """
            SELECT COUNT(*) FROM (
                SELECT r.id FROM dataset_repos r
                WHERE r.updated_at >= :cutoff OR r.created_at >= :cutoff
                UNION
                SELECT DISTINCT v.repo_id FROM dataset_versions_tb v
                WHERE v.updated_at >= :cutoff OR v.created_at >= :cutoff
            ) x
            """
        )
        active_repos_7d = int(
            (await self.session.execute(active_sql, {"cutoff": cutoff})).scalar_one() or 0
        )

        return total_repos, total_versions, active_repos_7d

    async def get_repo_source_distribution(self) -> List[Dict[str, Any]]:
        label = func.coalesce(
            func.nullif(func.trim(DatasetRepoModel.repo_source), ""),
            "(unknown)",
        )
        stmt = (
            select(label.label("label"), func.count(DatasetRepoModel.id).label("count"))
            .group_by(label)
            .order_by(func.count(DatasetRepoModel.id).desc())
        )
        rows = await self.session.execute(stmt)
        return [{"label": r.label, "count": int(r.count)} for r in rows]

    async def get_ais_project_sync_distribution(self) -> List[Dict[str, Any]]:
        """
        Not synced：dataset_repos 在 compass_admin_ais_repo_mapping 中无任何行。
        各 AIS project：该 ais_project_id 下 DISTINCT repo_id 的数量（展示 compass_ais_project.project_display_name）。
        同一 repo 映射多个 project 时，在每个 project 各计一次；饼图占比以本列表各 count 之和为分母。
        """
        ns_sql = text(
            """
            SELECT COUNT(*) AS cnt FROM dataset_repos r
            WHERE NOT EXISTS (
                SELECT 1 FROM compass_admin_ais_repo_mapping m WHERE m.repo_id = r.id
            )
            """
        )
        not_synced = int((await self.session.execute(ns_sql)).scalar_one() or 0)

        pp_sql = text(
            """
            SELECT ais_project_id, COUNT(DISTINCT repo_id) AS cnt
            FROM compass_admin_ais_repo_mapping
            GROUP BY ais_project_id
            ORDER BY cnt DESC
            """
        )
        pp_rows = (await self.session.execute(pp_sql)).all()

        proj_rows = await self.session.execute(
            select(CompassAisProject.ais_project_id, CompassAisProject.name)
        )
        id_to_name = {int(pr.ais_project_id): pr.name for pr in proj_rows.all()}

        out: List[Dict[str, Any]] = []
        if not_synced > 0:
            out.append({"label": "Not synced", "count": not_synced})
        for row in pp_rows:
            pid = int(row.ais_project_id)
            c = int(row.cnt)
            if c <= 0:
                continue
            label = id_to_name.get(pid) or f"AIS project {pid}"
            out.append({"label": label, "count": c})

        out.sort(key=lambda x: -x["count"])
        return out

    async def get_repo_created_by_stats(self) -> List[Dict[str, Any]]:
        """
        按创建者标识合并：dataset_repos.created_by 计 repo 数，
        dataset_versions_tb.created_by 计 version 数（同一展示名一行，含仅有一种贡献的用户）。
        """
        rlabel = func.coalesce(
            func.nullif(func.trim(DatasetRepoModel.created_by), ""),
            "(unknown)",
        )
        repo_stmt = select(
            rlabel.label("creator"),
            func.count(DatasetRepoModel.id).label("repo_count"),
        ).group_by(rlabel)
        rows_repo = await self.session.execute(repo_stmt)
        repo_map: Dict[str, int] = {r.creator: int(r.repo_count) for r in rows_repo}

        vlabel = func.coalesce(
            func.nullif(func.trim(DatasetVersionTbModel.created_by), ""),
            "(unknown)",
        )
        ver_stmt = select(
            vlabel.label("creator"),
            func.count(DatasetVersionTbModel.id).label("version_count"),
        ).group_by(vlabel)
        rows_ver = await self.session.execute(ver_stmt)
        ver_map: Dict[str, int] = {r.creator: int(r.version_count) for r in rows_ver}

        all_keys = set(repo_map) | set(ver_map)

        def sort_key(k: str) -> Tuple[int, int, str]:
            return (-repo_map.get(k, 0), -ver_map.get(k, 0), k)

        sorted_keys = sorted(all_keys, key=sort_key)
        return [
            {
                "creator": k,
                "repo_count": repo_map.get(k, 0),
                "version_count": ver_map.get(k, 0),
            }
            for k in sorted_keys
        ]

    async def get_storage_mode_distribution(self) -> List[Dict[str, Any]]:
        """按 dataset_repos.storage_mode 分组统计仓库数。"""
        label = func.coalesce(
            func.nullif(func.trim(DatasetRepoModel.storage_mode), ""),
            "(unknown)",
        )
        stmt = (
            select(label.label("label"), func.count(DatasetRepoModel.id).label("count"))
            .group_by(label)
            .order_by(func.count(DatasetRepoModel.id).desc())
        )
        rows = await self.session.execute(stmt)
        return [{"label": r.label, "count": int(r.count)} for r in rows]

    async def count_repos_linked_to_experiment_runs(self) -> int:
        """
        至少被一个 compass_experiment_runs.dataset_list（JSON 数组元素含 repo_id）引用过的 dataset_repos 数量。
        依赖 MySQL 8+ JSON_TABLE；dataset_list 须 JSON_VALID。
        """
        sql = text(
            """
            SELECT COUNT(*) AS n FROM dataset_repos r
            WHERE EXISTS (
                SELECT 1 FROM compass_experiment_runs er
                CROSS JOIN JSON_TABLE(
                    CAST(er.dataset_list AS JSON),
                    '$[*]' COLUMNS (rid INT PATH '$.repo_id')
                ) AS jt
                WHERE er.dataset_list IS NOT NULL
                  AND TRIM(er.dataset_list) != ''
                  AND JSON_VALID(er.dataset_list)
                  AND jt.rid IS NOT NULL
                  AND jt.rid = r.id
            )
            """
        )
        return int((await self.session.execute(sql)).scalar_one() or 0)

    async def count_cold_repos_vs_experiments(self, cold_stale_days: int = COLD_INACTIVE_DAYS) -> int:
        """
        冷数据：从未被任一 Run 的 dataset_list 引用，
        且 GREATEST(仓库 updated/created, 最新版本活动时间) 早于 now - cold_stale_days。
        """
        cold_cutoff = datetime.utcnow() - timedelta(days=cold_stale_days)
        sql = text(
            """
            SELECT COUNT(*) AS n FROM dataset_repos r
            WHERE NOT EXISTS (
                SELECT 1 FROM compass_experiment_runs er
                CROSS JOIN JSON_TABLE(
                    CAST(er.dataset_list AS JSON),
                    '$[*]' COLUMNS (rid INT PATH '$.repo_id')
                ) AS jt
                WHERE er.dataset_list IS NOT NULL
                  AND TRIM(er.dataset_list) != ''
                  AND JSON_VALID(er.dataset_list)
                  AND jt.rid IS NOT NULL
                  AND jt.rid = r.id
            )
            AND GREATEST(
                COALESCE(r.updated_at, r.created_at),
                COALESCE(
                    (
                        SELECT MAX(GREATEST(COALESCE(v.updated_at, v.created_at), v.created_at))
                        FROM dataset_versions_tb v
                        WHERE v.repo_id = r.id
                    ),
                    COALESCE(r.updated_at, r.created_at)
                )
            ) < :cold_cutoff
            """
        )
        return int((await self.session.execute(sql, {"cold_cutoff": cold_cutoff})).scalar_one() or 0)

    async def get_volume_and_modality_aggregates(
        self,
    ) -> Tuple[List[Dict[str, Any]], int, int, int, int, int]:
        """
        返回：
        - modality_distribution: [{label, count}] 按模态标签计仓库数（一仓多标签多计）
        - total_sample_rows: SUM(cached_num_rows)
        - total_text_tokens: 最新版本 sft_stats_report 全量 config/split 的 input+output token
        - total_image_sample_rows: 模态含 image 的仓库 cached_num_rows 之和
        - total_av_sample_rows: 模态含 audio 或 video 的仓库 cached_num_rows 之和
        - total_image_tokens: 各仓库最新版本中，metadata 模态含 image 时 data_verify_report.encode_metrics 估算的图片 token 之和
        """
        stmt = select(
            DatasetRepoModel.id,
            DatasetRepoModel.cached_modalities,
            DatasetRepoModel.cached_num_rows,
        )
        rows = (await self.session.execute(stmt)).all()

        modality_counts: Dict[str, int] = defaultdict(int)
        total_image_sample_rows = 0
        total_av_sample_rows = 0
        repo_ids: List[int] = []

        for rid, mod_raw, num_rows in rows:
            repo_ids.append(int(rid))
            nr = int(num_rows) if num_rows is not None else None
            mods = _modalities_from_cached(mod_raw if isinstance(mod_raw, str) else None)
            if not mods:
                modality_counts["(unspecified)"] += 1
            else:
                for m in mods:
                    modality_counts[m] += 1
            if nr is not None:
                if "image" in mods:
                    total_image_sample_rows += nr
                if "audio" in mods or "video" in mods:
                    total_av_sample_rows += nr

        total_sample_rows = int(
            await self.session.scalar(select(func.sum(DatasetRepoModel.cached_num_rows))) or 0
        )

        modality_list = [
            {"label": k, "count": v}
            for k, v in sorted(modality_counts.items(), key=lambda x: (-x[1], x[0]))
        ]

        total_text_tokens = 0
        total_image_tokens = 0
        if repo_ids:
            vrepo = DatasetVersionTbRepository(self.session)
            latest = await vrepo.get_latest_versions_for_repo_ids(repo_ids)
            for v in latest.values():
                rep = getattr(v, "sft_stats_report", None)
                total_text_tokens += _sum_sft_tokens_from_report(rep)
                meta = parse_json_field(getattr(v, "metadata_json", None))
                if "image" in _modalities_from_metadata(meta):
                    dvr = getattr(v, "data_verify_report", None)
                    total_image_tokens += _sum_encode_image_tokens_from_dvr(dvr)

        return (
            modality_list,
            total_sample_rows,
            total_text_tokens,
            total_image_sample_rows,
            total_av_sample_rows,
            total_image_tokens,
        )

    async def _daily_new_sample_rows_by_date(
        self,
        date_from: Optional[date],
        date_to: date,
        all_time: bool,
    ) -> Dict[str, int]:
        """按版本创建日汇总 metadata.num_rows（无效/缺失计 0）。"""
        where_parts = ["DATE(v.created_at) <= :date_to"]
        params: Dict[str, Any] = {"date_to": date_to}
        if not all_time and date_from is not None:
            where_parts.append("DATE(v.created_at) >= :date_from")
            params["date_from"] = date_from
        where_sql = " AND ".join(where_parts)
        sql = text(
            f"""
            SELECT DATE(v.created_at) AS d,
                   COALESCE(SUM(
                     CASE
                       WHEN v.metadata IS NOT NULL
                            AND JSON_VALID(v.metadata)
                            AND JSON_EXTRACT(v.metadata, '$.num_rows') IS NOT NULL
                            AND JSON_TYPE(JSON_EXTRACT(v.metadata, '$.num_rows')) IN ('INTEGER', 'DOUBLE')
                       THEN CAST(JSON_UNQUOTE(JSON_EXTRACT(v.metadata, '$.num_rows')) AS UNSIGNED)
                       ELSE 0
                     END
                   ), 0) AS cnt
            FROM dataset_versions_tb v
            WHERE {where_sql}
            GROUP BY DATE(v.created_at)
            ORDER BY d
            """
        )
        rows = (await self.session.execute(sql, params)).all()
        return {str(r.d): int(r.cnt or 0) for r in rows if r.d is not None}

    async def _daily_derived_from_new_versions(
        self,
        date_from: Optional[date],
        date_to: date,
        all_time: bool,
    ) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
        """按版本创建日：SFT 文本 token、含 image 的样本行、含音视频的样本行、含 image 的 encode 图片 token 估计。"""
        d_ver = func.date(DatasetVersionTbModel.created_at)
        conds = [d_ver <= date_to]
        if not all_time and date_from is not None:
            conds.append(d_ver >= date_from)
        stmt = select(
            DatasetVersionTbModel.created_at,
            DatasetVersionTbModel.metadata_json,
            DatasetVersionTbModel.sft_stats_report,
            DatasetVersionTbModel.data_verify_report,
        ).where(and_(*conds))
        rows = (await self.session.execute(stmt)).all()
        tok_by: Dict[str, int] = defaultdict(int)
        img_rows_by: Dict[str, int] = defaultdict(int)
        av_rows_by: Dict[str, int] = defaultdict(int)
        img_tok_by: Dict[str, int] = defaultdict(int)
        for row in rows:
            ca = row.created_at
            if ca is None:
                continue
            dk = ca.date().isoformat() if hasattr(ca, "date") else str(ca)[:10]
            tok_by[dk] += _sum_sft_tokens_from_report(row.sft_stats_report)
            meta = parse_json_field(row.metadata_json)
            mods = _modalities_from_metadata(meta)
            nr = _num_rows_from_metadata(meta)
            if "image" in mods:
                img_rows_by[dk] += nr
                img_tok_by[dk] += _sum_encode_image_tokens_from_dvr(row.data_verify_report)
            if "audio" in mods or "video" in mods:
                av_rows_by[dk] += nr
        return dict(tok_by), dict(img_rows_by), dict(av_rows_by), dict(img_tok_by)

    async def get_version_creator_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 created_by 聚合 dataset_versions_tb：
        Repo 数量（DISTINCT repo_id）、Version 数量、Split 数量、总行数、总大小（字节）。
        date_from / date_to 格式: "YYYY-MM-DD"（date_from 含，date_to 不含）
        """
        stmt = select(
            DatasetVersionTbModel.repo_id,
            DatasetVersionTbModel.created_by,
            DatasetVersionTbModel.all_configs,
            DatasetVersionTbModel.metadata_json,
            DatasetVersionTbModel.size_bytes,
        )
        d_ver = func.date(DatasetVersionTbModel.created_at)
        if date_from:
            stmt = stmt.where(d_ver >= date_from)
        if date_to:
            stmt = stmt.where(d_ver <= date_to)
        rows = (await self.session.execute(stmt)).all()

        stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "repos": set(), "version_count": 0, "split_count": 0,
            "total_rows": 0, "total_size_bytes": 0,
        })

        for repo_id, created_by, all_configs, metadata_json, size_bytes in rows:
            creator = (str(created_by or "").strip()) or "(unknown)"
            s = stats[creator]
            s["repos"].add(int(repo_id))
            s["version_count"] += 1
            s["total_size_bytes"] += int(size_bytes or 0)
            # total_rows: use metadata.num_rows (authoritative sum across all splits)
            if isinstance(metadata_json, dict):
                nr = metadata_json.get("num_rows")
                if nr is not None:
                    try:
                        s["total_rows"] += int(nr)
                    except (TypeError, ValueError):
                        pass
            # split_count: count splits across all configs
            if isinstance(all_configs, list):
                for cfg in all_configs:
                    if isinstance(cfg, dict):
                        splits = cfg.get("splits")
                        if isinstance(splits, list):
                            s["split_count"] += len(splits)

        result = [
            {
                "creator": creator,
                "repo_count": len(s["repos"]),
                "version_count": s["version_count"],
                "split_count": s["split_count"],
                "total_rows": s["total_rows"],
                "total_size_bytes": s["total_size_bytes"],
            }
            for creator, s in stats.items()
        ]
        result.sort(key=lambda x: (-x["repo_count"], -x["version_count"], x["creator"]))
        return result

    async def get_scene_distribution(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按场景标签聚合 dataset_versions_tb.scene（逗号分隔），返回 [{scene, count}]。
        date_from / date_to 格式: "YYYY-MM-DD"（date_from 含，date_to 不含）
        """
        stmt = select(DatasetVersionTbModel.scene)
        d_ver = func.date(DatasetVersionTbModel.created_at)
        if date_from:
            stmt = stmt.where(d_ver >= date_from)
        if date_to:
            stmt = stmt.where(d_ver <= date_to)
        rows = (await self.session.execute(stmt)).all()

        counts: Dict[str, int] = defaultdict(int)
        for (scene,) in rows:
            if not scene or not scene.strip():
                counts["Unknown"] += 1
                continue
            for tag in scene.split(','):
                tag = tag.strip()
                if tag:
                    counts[tag] += 1

        result = [{"scene": k, "count": v} for k, v in counts.items()]
        result.sort(key=lambda x: -x["count"])
        return result

    async def get_schema_format_distribution(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 dataset_versions_tb.schema_format 聚合，返回 [{schema_format, count}]。
        date_from / date_to 格式: "YYYY-MM-DD"（两端均含）
        """
        stmt = select(DatasetVersionTbModel.schema_format)
        d_ver = func.date(DatasetVersionTbModel.created_at)
        if date_from:
            stmt = stmt.where(d_ver >= date_from)
        if date_to:
            stmt = stmt.where(d_ver <= date_to)
        rows = (await self.session.execute(stmt)).all()

        counts: Dict[str, int] = defaultdict(int)
        for (fmt,) in rows:
            label = (str(fmt or "").strip()) or "Unknown"
            counts[label] += 1

        result = [{"schema_format": k, "count": v} for k, v in counts.items()]
        result.sort(key=lambda x: -x["count"])
        return result

    async def get_modality_distribution(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 dataset_versions_tb.metadata->modalities 聚合（一个 version 可有多个 modality），
        返回 [{modality, count}]。date_from / date_to 格式: "YYYY-MM-DD"（两端均含）
        """
        stmt = select(DatasetVersionTbModel.metadata_json)
        d_ver = func.date(DatasetVersionTbModel.created_at)
        if date_from:
            stmt = stmt.where(d_ver >= date_from)
        if date_to:
            stmt = stmt.where(d_ver <= date_to)
        rows = (await self.session.execute(stmt)).all()

        counts: Dict[str, int] = defaultdict(int)
        for (meta,) in rows:
            mods = _modalities_from_metadata(meta)
            if not mods:
                counts["Unknown"] += 1
            else:
                for m in mods:
                    counts[m] += 1

        result = [{"modality": k, "count": v} for k, v in counts.items()]
        result.sort(key=lambda x: -x["count"])
        return result

    async def get_creation_increment_trend(
        self,
        *,
        date_from: Optional[date],
        date_to: date,
        all_time: bool = False,
    ) -> List[Dict[str, Any]]:
        """每日增量：仓库/版本/样本行/SFT 文本 token/含图与含音视频样本行/新建版本的图片 token（encode 估计）。

        日历过滤与 SFT 概览一致；all_time 时仅上限 date_to。
        """
        d_repo = func.date(DatasetRepoModel.created_at)
        conds_r = [d_repo <= date_to]
        if not all_time and date_from is not None:
            conds_r.append(d_repo >= date_from)
        stmt_r = (
            select(d_repo.label("d"), func.count().label("c"))
            .where(and_(*conds_r))
            .group_by(d_repo)
            .order_by(d_repo)
        )
        rows_r = (await self.session.execute(stmt_r)).all()
        map_r = {str(r.d): int(r.c) for r in rows_r if r.d is not None}

        d_ver = func.date(DatasetVersionTbModel.created_at)
        conds_v = [d_ver <= date_to]
        if not all_time and date_from is not None:
            conds_v.append(d_ver >= date_from)
        stmt_v = (
            select(d_ver.label("d"), func.count().label("c"))
            .where(and_(*conds_v))
            .group_by(d_ver)
            .order_by(d_ver)
        )
        rows_v = (await self.session.execute(stmt_v)).all()
        map_v = {str(r.d): int(r.c) for r in rows_v if r.d is not None}

        map_s = await self._daily_new_sample_rows_by_date(date_from, date_to, all_time)
        map_t, map_ir, map_avr, map_it = await self._daily_derived_from_new_versions(
            date_from, date_to, all_time
        )

        all_dates = sorted(
            set(map_r)
            | set(map_v)
            | set(map_s)
            | set(map_t)
            | set(map_ir)
            | set(map_avr)
            | set(map_it)
        )
        return [
            {
                "date": d,
                "new_repos": map_r.get(d, 0),
                "new_versions": map_v.get(d, 0),
                "new_sample_rows": map_s.get(d, 0),
                "new_text_tokens": map_t.get(d, 0),
                "new_image_sample_rows": map_ir.get(d, 0),
                "new_av_sample_rows": map_avr.get(d, 0),
                "new_image_tokens": map_it.get(d, 0),
            }
            for d in all_dates
        ]
