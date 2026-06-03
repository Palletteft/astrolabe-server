# Task Management 开发手册

## 概述

Task Management 模块是一个轻量级的分布式任务调度系统，支持定时任务（interval/cron）和一次性任务（once）。核心设计：

- **任务定义**存储在 `compass_admin_scheduled_task` 表，调度器持续轮询
- **原子认领**：通过 `UPDATE … WHERE` 保证同一任务在多实例下只被一个进程执行
- **心跳续约**：任务执行期间，独立线程每 30s 刷新 `last_run_at`，防止超时被误认领
- **环境隔离**：`env_tag` 字段匹配，本地/test/live 调度器互不干扰

---

## 关键文件

| 文件 | 职责 |
|---|---|
| `app/services/task_registry.py` | 注册表：`@register_task` 装饰器，key → async 函数的映射 |
| `app/services/task_scheduler.py` | 调度循环：轮询 due 任务、认领、执行、心跳 |
| `app/services/task_scheduler_service.py` | 业务层：CRUD 操作，供 API router 调用 |
| `app/infra/db/models/scheduled_task.py` | ORM 模型：`compass_admin_scheduled_task` 表结构 |
| `app/schemas/scheduled_task.py` | Pydantic schema：请求/响应模型 |
| `app/routers/api/scheduled_tasks.py` | REST API：增删改查、手动触发 |

---

## 接入新任务：完整步骤

### Step 1 — 实现任务函数

在 `app/services/` 下新建或找到合适的模块，用 `@register_task` 装饰器注册：

```python
# app/services/my_domain/my_task.py
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.services.task_registry import register_task

logger = logging.getLogger(__name__)


@register_task(
    "my_domain.my_task",               # 全局唯一 key，建议格式：domain.action
    description="一句话说明这个任务做什么",
)
async def run_my_task(payload: Optional[Dict[str, Any]] = None) -> None:
    """
    payload 是从 DB 里反序列化的 dict，调度器原样传入。
    任务函数必须是 async，且只接受一个 payload 参数。
    """
    if not payload:
        logger.error("[my_task] missing payload")
        return

    # 取 payload 参数
    some_id = payload.get("some_id")
    if not some_id:
        logger.error("[my_task] payload missing some_id: %s", payload)
        return

    logger.info("[my_task] START some_id=%s", some_id)

    # 实际业务逻辑
    # ...

    logger.info("[my_task] FINISH some_id=%s", some_id)
```

**注意事项**：
- key 在整个进程内全局唯一，重复注册会打 warning 并覆盖
- 函数必须是 `async def`，不能是同步函数（CPU 密集型操作请用 `await asyncio.to_thread(...)` 包裹）
- payload 可以是 `None`（手动触发且无 payload 时）
- 不要在函数里捕获所有异常后静默失败，调度器会捕获未处理异常并标记 `failed`

### Step 2 — 确保模块被导入

注册装饰器是副作用注册，**模块必须被 import 才能生效**。在 `task_scheduler.py` 的 lifespan 启动逻辑里已有：

```python
import app.services.task_registry        # noqa
import app.services.dataset.analysis_task  # noqa
```

在这里加上你的模块：

```python
# app/services/task_scheduler.py — start_task_scheduler_loop() 函数内
import app.services.task_registry
import app.services.dataset.analysis_task
import app.services.my_domain.my_task     # ← 新增
```

### Step 3 — 写入数据库记录

任务函数注册完成后，需要在数据库里创建一条对应的任务记录。有两种方式：

#### 方式 A：通过 REST API（推荐用于手动/临时任务）

```bash
curl -X POST http://localhost:8080/api/scheduled-tasks \
  -H "Content-Type: application/json" \
  -d '{
    "task_name": "my-task-unique-name",
    "task_type": "my_domain_type",
    "description": "任务说明",
    "task_function": "my_domain.my_task",
    "schedule_type": "interval",
    "schedule_value": "3600",
    "enabled": 1,
    "timeout_seconds": 300
  }'
```

#### 方式 B：在业务代码里自动写入（推荐用于由上传/事件触发的一次性任务）

参考 `app/routers/api/datasets.py` 的 `_insert_dataset_analysis_scheduled_task` 函数：

```python
import os
from app.infra.db import AsyncSessionLocal
from app.services.task_scheduler_service import ScheduledTaskService

async def _schedule_my_task(some_id: int, some_name: str) -> None:
    env_tag = (os.environ.get("environment") or "").strip().lower()
    task_name = f"MY-TASK-{some_name}-{some_id}"   # 保证唯一，通常带业务 ID

    async with AsyncSessionLocal() as session:
        svc = ScheduledTaskService(session)
        await svc.submit_task(
            task_name=task_name,
            task_function="my_domain.my_task",
            task_type="my_domain_type",
            description=f"Process {some_name} id={some_id}",
            task_payload={"some_id": some_id, "some_name": some_name},
            timeout_seconds=300,
            env_tag=env_tag,
            created_by="system",
        )
        await session.commit()
```

`submit_task` 的 upsert 语义：如果同名任务已存在，重置状态让它重新执行；如果不存在，创建新记录。

**backfill 场景**（不希望重新运行已成功的任务）：传入 `skip_if_succeeded=True`：

```python
await svc.submit_task(
    ...,
    skip_if_succeeded=True,   # 已 success 的任务保持原状，不重置
)
```

---

## 字段说明

### `schedule_type` / `schedule_value`

| schedule_type | schedule_value | 行为 |
|---|---|---|
| `once` | 任意（忽略） | 执行一次后自动 `enabled=0` |
| `interval` | 秒数字符串，如 `"3600"` | 每隔 N 秒执行一次 |
| `cron` | cron 表达式，如 `"0 3 * * *"` | 按 cron 调度（依赖 `croniter`） |

### `timeout_seconds`

调度器用 `last_run_at < now - timeout_seconds` 判断任务是否超时可重认领。
心跳线程每 30s 刷新 `last_run_at`，所以 `timeout_seconds` 应 > 30（建议设为预期耗时的 2–3 倍）。
**不要**把 timeout 理解为"执行超过这么久就杀掉"——调度器不会 kill 任务，只是允许其他进程重新认领。

### `env_tag`

- 空字符串 `""` = 本地开发（未设置 `environment` 环境变量）
- `"test"` / `"live"` = 对应环境
- 匹配规则：`COALESCE(env_tag, '') = :env_tag`，精确匹配，NULL 等价于 `""`

业务代码里统一用：
```python
env_tag = (os.environ.get("environment") or "").strip().lower()
```

### `task_name`

数据库 UNIQUE KEY。**对于有多个业务对象（如多个 dataset config）的任务，`task_name` 必须包含业务 ID，否则后写入的会覆盖前一个 payload**，导致只有最后一个对象被处理。

```python
# ✅ 正确：每个 config 独立一行
task_name = f"SFT-{namespace}-{repo_name}-{version_id}-{config_name}"

# ❌ 错误：所有 config 共用一个 task_name，后者覆盖前者
task_name = f"SFT-{namespace}-{repo_name}-{version_id}"
```

---

## 任务状态流转

```
NULL (初始/重置)
    ↓ 调度器认领
"running"  ← 心跳每 30s 刷新 last_run_at
    ↓ 执行完成
"success" / "failed"
    ↓ once 类型额外置
enabled = 0
```

`"failed"` 时 `last_error` 字段会保存最后 2000 字符的 traceback，可在管理页面查看。

---

## 前端管理页面

路径：`/management/tasks`（需要 BE 角色）

功能：
- 查看所有任务列表，支持按 type 筛选和关键词搜索
- 查看任务 payload（JSON 格式）
- 手动触发（Run Now）
- 查看最后执行时间、耗时、executor_node、env_tag

对于 `dataset_sft_analysis` 和 `dataset_language_detection` 类型的任务，payload 里有 `namespace`/`repo_name`/`version_seq` 时，页面会自动渲染跳转到 dataset 详情页的链接。

如需给新 task type 添加类似的超链接，在 `astrolabe-web/app/(main)/management/tasks/page.tsx` 的任务行里参考：

```tsx
{(task.task_type === 'dataset_sft_analysis' || task.task_type === 'my_new_type') &&
  task.task_payload?.some_id && (
    <Link href={`/some-page/${task.task_payload.some_id}`} ...>
      跳转链接文字
    </Link>
)}
```

同时在 `TypeBadge` 的 `colors` map 里给新 type 加颜色：

```tsx
const colors: Record<string, string> = {
  // ...
  my_domain_type: 'bg-indigo-50 text-indigo-700 border-indigo-200/80',
};
```

---

## 常见问题

**Q：任务注册了但调度器找不到，日志报 `function not found in registry`**
A：模块没有被 import。检查 `task_scheduler.py` 里是否加了 `import app.services.my_domain.my_task`。

**Q：任务一直是 `running` 状态，staleness 持续增长超过 timeout**
A：心跳线程（`_heartbeat_loop`）依赖 `SyncSessionLocal` 同步会话，检查 DB 连接是否正常。`staleness > timeout_seconds` 后调度器会重新认领。

**Q：同一个任务在 test 环境创建，local 调度器拉不到**
A：`env_tag` 精确匹配。test 环境创建的任务 `env_tag='test'`，local 调度器的 `env_tag=''`，无法认领，符合预期。

**Q：想立即触发一个已完成的 `once` 任务重新跑**
A：调用 `POST /api/scheduled-tasks/{id}/trigger`，会自动将 `enabled=1`、`next_run_at=now`、`last_run_status=NULL`。

**Q：多个 config 只有一个被处理**
A：`task_name` 没有包含 config 标识，参考"字段说明 → task_name"一节。
