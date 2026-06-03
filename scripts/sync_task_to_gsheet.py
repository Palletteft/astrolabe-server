"""
一次性脚本：从 DB 查 id=21 的评测任务，写入 Google Sheet。
用法：在项目根目录下运行
    python scripts/sync_task_to_gsheet.py
"""
import asyncio
import os
import sys

# 确保能 import app 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import gspread
from oauth2client.service_account import ServiceAccountCredentials
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import select

from app.infra.config import settings
from app.infra.db.models.evaluate_task import EvaluateTask

# ── 配置 ──────────────────────────────────────────────────────────────────────

TASK_ID = 21

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRED_FILE   = os.path.join(_PROJECT_ROOT, "conf", "token.json")
GSHEET_NAME = "Compass-eval Scheduler Platform"
HEADERS     = ["TaskID", "ModelName", "ModelPath", "TaskList",
               "SheetName", "ModelType", "Priority", "Status", "Remark", "ModelVersionID"]

# ── gsheet 写入 ────────────────────────────────────────────────────────────────

def write_to_gsheet(record: EvaluateTask) -> None:
    creds = ServiceAccountCredentials.from_json_keyfile_name(CRED_FILE)
    spreadsheet = gspread.authorize(creds).open(GSHEET_NAME)
    sheets = {ws.title: ws for ws in spreadsheet.worksheets()}

    sheet_name = record.sheet_name
    row = [
        31,
        "model=" + record.model_name+",alias=" + record.model_name + "ttrrriiidd"+ ",max_tokens=8192",
        "http://10.249.33.163:30000/v1/chat/completions",
        ",".join(json.loads(record.task_list)) if record.task_list else "",
        record.sheet_name,
        "CompassSPGPT",
        record.priority,
        "Todo",
        record.remark or ""
    ]

    if sheet_name in sheets:
        sheets[sheet_name].append_rows([row])
        print(f"[OK] Appended row to existing sheet '{sheet_name}'")
    else:
        cols = len(HEADERS) + 5
        ws = spreadsheet.add_worksheet(title=sheet_name, rows=100, cols=cols)
        ws.update([HEADERS, row])
        print(f"[OK] Created sheet '{sheet_name}' and wrote header + row")


# ── 主流程 ────────────────────────────────────────────────────────────────────

async def main() -> None:
    engine = create_async_engine(settings.database_url, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        stmt = select(EvaluateTask).where(EvaluateTask.id == TASK_ID)
        result = await session.execute(stmt)
        record = result.scalars().first()

    await engine.dispose()

    if record is None:
        print(f"[ERROR] No record found with id={TASK_ID}")
        sys.exit(1)

    print(f"[INFO] Found task: id={record.id}, model={record.model_name}, sheet={record.sheet_name}")
    write_to_gsheet(record)


if __name__ == "__main__":
    asyncio.run(main())
