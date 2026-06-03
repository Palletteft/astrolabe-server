#!/usr/bin/env python3
"""
逐条读取 dataset_repos 表数据，逐条更新 repo_description 字段的脚本。

使用方法：
    python scripts/update_dataset_repos_description.py

注意：需在项目根目录执行，确保 .env 或环境变量中的数据库配置正确。
"""
import asyncio
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import select

from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo


def _format_description(text):
    """含 Dataset Card for 的制表符行 → ##；其余含制表符的行 → ###"""
    # 只合并多余空行，不用 strip() 以免去掉行首制表符
    text = text.strip('\n')
    while '\n\n\n' in text:
        text = text.replace('\n\n\n', '\n\n')
    lines = text.split('\n')
    result = []

    for line in lines:
        # 有制表符或前导空白（可能是空格替代制表符）
        has_indent = '\t' in line or (line and line != line.lstrip())
        if has_indent and line.strip():
            stripped = line.replace('\t', ' ').strip()
            if 'Dataset Card for' in line and '#' not in line:
                result.append('## ' + stripped)
            else:
                result.append('### ' + stripped)
        else:
            result.append(line)

    return '\n'.join(result)


def _compute_new_description(repo: DatasetRepo) -> str | None:
    """根据当前 repo_description 计算新值，无描述时返回 None（不更新）"""
    if repo.repo_description is None:
        return None
    return _format_description(repo.repo_description)


async def process_one(last_id: int) -> int | None:
    """
    按 id 游标读取一条记录，更新 repo_description 并打印新旧值。
    返回本条 id，若无更多数据则返回 None。
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(DatasetRepo)
            .where(DatasetRepo.id > last_id)
            .order_by(DatasetRepo.id.asc())
            .limit(1)
        )
        repo = result.scalar_one_or_none()
        if repo is None:
            return None

        old_desc = repo.repo_description
        new_description = _compute_new_description(repo)

        print(f"--- id={repo.id} {repo.namespace}/{repo.repo_name} ---")
        print(f"旧 repo_description:\n{old_desc!r}")
        print(f"新 repo_description:\n{new_description!r}")

        if new_description is not None and new_description != old_desc:
            repo.repo_description = new_description
            session.add(repo)
            await session.commit()
        # 无需更新时 session 自动关闭，不做 rollback

        return repo.id


async def main():
    """主流程：逐条读取、逐条更新"""
    last_id = 0
    total_processed = 0

    try:
        while True:
            next_id = await process_one(last_id)
            if next_id is None:
                break
            total_processed += 1
            last_id = next_id
            print(f"已处理 {total_processed} 条")
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        raise

    print("更新完成")


if __name__ == "__main__":
    asyncio.run(main())
