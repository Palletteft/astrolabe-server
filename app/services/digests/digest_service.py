"""摘要服务 — 编排数据采集、LLM 总结、存储和 SeaTalk 推送。"""
from __future__ import annotations

import logging
import traceback
from datetime import date, timedelta
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.activity_digest import ActivityDigest
from app.infra.seatalk.client import seatalk_client
from app.repositories.activity_digest_repository import ActivityDigestRepository
from app.services.digests.data_collector import DataCollector
from app.services.digests.llm_summarizer import generate_summary

logger = logging.getLogger(__name__)


class DigestService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repo = ActivityDigestRepository(session)
        self.collector = DataCollector(session)

    async def generate_personal_digest(
        self,
        user_email: str,
        date_from: date,
        date_to: date,
        send_notification: bool = False,
    ) -> ActivityDigest:
        """为单个用户生成日报/周报。"""
        digest_type = "daily" if date_from == date_to else "weekly"

        # 创建 pending 记录
        digest = ActivityDigest(
            digest_type=digest_type,
            scope_type="personal",
            scope_key=user_email,
            date_from=date_from,
            date_to=date_to,
            status="generating",
        )
        digest = await self.repo.create(digest)

        try:
            # 采集数据
            personal_data = await self.collector.collect_personal(user_email, date_from, date_to)
            structured = personal_data.model_dump()

            # 如果没有任何活动，跳过 LLM 总结
            if not (personal_data.datasets or personal_data.experiment_runs
                    or personal_data.models or personal_data.evaluations):
                digest = await self.repo.update_fields(
                    digest.id,
                    structured_data=structured,
                    llm_summary="今天没有在 Compass 平台上的活动记录。",
                    status="completed",
                )
                return digest

            # LLM 总结
            llm_summary = await generate_summary(structured, digest_type)

            # 更新记录
            digest = await self.repo.update_fields(
                digest.id,
                structured_data=structured,
                llm_summary=llm_summary,
                status="completed",
            )

            # SeaTalk 通知
            if send_notification:
                await self._send_personal_notification(user_email, digest_type, date_from, date_to, llm_summary)

        except Exception:
            error_msg = traceback.format_exc()[-2000:]
            logger.exception("Failed to generate digest for %s", user_email)
            digest = await self.repo.update_fields(
                digest.id,
                status="failed",
                error_message=error_msg,
            )

        return digest

    async def generate_team_digest(
        self,
        team_name: str,
        date_from: date,
        date_to: date,
        send_notification: bool = False,
    ) -> ActivityDigest:
        """为团队生成周报。"""
        digest = ActivityDigest(
            digest_type="weekly",
            scope_type="team",
            scope_key=team_name,
            date_from=date_from,
            date_to=date_to,
            status="generating",
        )
        digest = await self.repo.create(digest)

        try:
            team_data = await self.collector.collect_team(team_name, date_from, date_to)
            structured = team_data.model_dump()

            if not team_data.members:
                digest = await self.repo.update_fields(
                    digest.id,
                    structured_data=structured,
                    llm_summary=f"团队 {team_name} 本周没有在 Compass 平台上的活动记录。",
                    status="completed",
                )
                return digest

            llm_summary = await generate_summary(structured, "weekly")

            digest = await self.repo.update_fields(
                digest.id,
                structured_data=structured,
                llm_summary=llm_summary,
                status="completed",
            )

            if send_notification:
                await self._send_team_notification(team_name, date_from, date_to, llm_summary)

        except Exception:
            error_msg = traceback.format_exc()[-2000:]
            logger.exception("Failed to generate team digest for %s", team_name)
            digest = await self.repo.update_fields(
                digest.id,
                status="failed",
                error_message=error_msg,
            )

        return digest

    async def generate_all_daily(self, target_date: Optional[date] = None) -> int:
        """为所有活跃用户生成当天的日报。返回生成数量。"""
        if target_date is None:
            target_date = date.today()

        emails = await self.collector.get_all_active_emails()
        logger.info("Generating daily digests for %d users, date=%s", len(emails), target_date)

        count = 0
        for email in emails:
            try:
                await self.generate_personal_digest(email, target_date, target_date)
                count += 1
            except Exception:
                logger.exception("Failed to generate daily digest for %s", email)
        return count

    async def generate_all_weekly(self, week_end: Optional[date] = None) -> int:
        """为所有团队生成本周周报。返回生成数量。"""
        if week_end is None:
            week_end = date.today()
        week_start = week_end - timedelta(days=6)

        teams = await self.collector.get_all_teams()
        logger.info("Generating weekly digests for %d teams, %s ~ %s", len(teams), week_start, week_end)

        count = 0
        for team in teams:
            try:
                await self.generate_team_digest(team, week_start, week_end)
                count += 1
            except Exception:
                logger.exception("Failed to generate weekly digest for team %s", team)
        return count

    # ──────────────────────────────────────────────────────────────────────
    #  手动发送
    # ──────────────────────────────────────────────────────────────────────

    async def send_digest(self, digest_id: int) -> None:
        """根据 digest_id 读取记录，拼接 llm_summary + user_notes 发送 SeaTalk。"""
        digest = await self.repo.get_by_id(digest_id)
        if digest is None:
            raise ValueError(f"Digest {digest_id} not found")

        # 拼接发送内容
        parts = []
        if digest.llm_summary:
            parts.append(digest.llm_summary)
        if digest.user_notes:
            parts.append(f"\n--- 备注 ---\n{digest.user_notes}")
        content = "\n".join(parts) if parts else "(无内容)"

        date_from = digest.date_from
        date_to = digest.date_to

        if digest.scope_type == "personal":
            await self._send_personal_notification(
                digest.scope_key, digest.digest_type, date_from, date_to, content,
            )
        else:
            await self._send_team_notification(
                digest.scope_key, date_from, date_to, content,
            )

    # ──────────────────────────────────────────────────────────────────────
    #  重新生成
    # ──────────────────────────────────────────────────────────────────────

    async def regenerate_digest(self, digest_id: int) -> ActivityDigest:
        """重新采集数据 + LLM 总结，覆盖原记录，保留 user_notes。"""
        digest = await self.repo.get_by_id(digest_id)
        if digest is None:
            raise ValueError(f"Digest {digest_id} not found")

        await self.repo.update_fields(digest_id, status="generating", error_message=None)

        try:
            if digest.scope_type == "personal":
                personal_data = await self.collector.collect_personal(
                    digest.scope_key, digest.date_from, digest.date_to,
                )
                structured = personal_data.model_dump()

                if not (personal_data.datasets or personal_data.experiment_runs
                        or personal_data.models or personal_data.evaluations):
                    llm_summary = "该时间段内没有在 Compass 平台上的活动记录。"
                else:
                    llm_summary = await generate_summary(structured, digest.digest_type)
            else:
                team_data = await self.collector.collect_team(
                    digest.scope_key, digest.date_from, digest.date_to,
                )
                structured = team_data.model_dump()

                if not team_data.members:
                    llm_summary = f"团队 {digest.scope_key} 该时间段内没有在 Compass 平台上的活动记录。"
                else:
                    llm_summary = await generate_summary(structured, digest.digest_type)

            digest = await self.repo.update_fields(
                digest_id,
                structured_data=structured,
                llm_summary=llm_summary,
                status="completed",
            )
        except Exception:
            error_msg = traceback.format_exc()[-2000:]
            logger.exception("Failed to regenerate digest %d", digest_id)
            digest = await self.repo.update_fields(
                digest_id,
                status="failed",
                error_message=error_msg,
            )

        return digest

    # ──────────────────────────────────────────────────────────────────────
    #  SeaTalk 通知
    # ──────────────────────────────────────────────────────────────────────

    async def _send_personal_notification(
        self, email: str, digest_type: str, date_from: date, date_to: date, summary: str,
    ) -> None:
        try:
            employee_code = await seatalk_client.get_employee_code_by_email(email)
            if not employee_code:
                logger.warning("SeaTalk: no employee_code for %s — skipping notification", email)
                return

            type_label = "日报" if digest_type == "daily" else "周报"
            date_label = str(date_from) if date_from == date_to else f"{date_from} ~ {date_to}"
            message = f"📋 Compass {type_label}（{date_label}）\n\n{summary}"

            await seatalk_client.send_message_to_bot_user(employee_code, message)
        except Exception:
            logger.exception("Failed to send SeaTalk notification to %s", email)

    async def _send_team_notification(
        self, team_name: str, date_from: date, date_to: date, summary: str,
    ) -> None:
        try:
            date_label = f"{date_from} ~ {date_to}"
            message = f"📊 Compass 团队周报 — {team_name}（{date_label}）\n\n{summary}"

            await seatalk_client.send_message_to_group(message)
        except Exception:
            logger.exception("Failed to send team SeaTalk notification for %s", team_name)
