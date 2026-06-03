# 实验异步提交与排队调度 技术方案

## 1. 背景与目标

### 1.1 当前状态

当前 `create_experiment_run` 接口是**同步提交**模式：
1. 前端调用 `POST /api/v1/experiments/{ais_experiment_id}/runs`
2. 服务端在请求处理过程中**直接调用 `_ais_create_run()`**（即 `ais training create run` CLI）
3. AIS 返回 `runId` 后，写入 `compass_experiment_runs` 表，返回前端

**问题**：
- API 请求阻塞在 AIS CLI 调用上，响应时间长
- 无法实现基于 Team GPU 配额的排队机制
- 资源分配无法精细控制（dedicated vs shared quota）

### 1.2 目标

将实验提交改为**异步排队**模式：
- 提交时只入库排队，不调用 AIS，API 立即返回
- 后台定时任务轮询队列，根据 Quota 策略决定提交
- 先消费 dedicated quota，再使用 shared quota，精细化资源调度

---

## 2. 整体架构

```
用户提交实验
    │
    ▼
┌──────────────────────────┐
│  POST /experiments/runs  │  ← API 接口（改造）
│  - 参数校验              │
│  - 构建快照/配置         │
│  - 写入 DB（status=5）   │
│  - 不再调用 AIS          │
│  - 立即返回              │
└──────────────────────────┘
    │
    ▼ (数据落库，status=QUEUED, priority, queued_at)
┌──────────────────────────┐
│  compass_experiment_runs │  ← 队列表
│  (既是业务表也是队列)     │
└──────────────────────────┘
    │
    ▼ (定时轮询)
┌──────────────────────────┐
│  实验排队调度任务          │  ← 新增定时任务
│  - 遍历 team dedicated   │
│  - 遍历 shared quota     │
│  - 按优先级/入队时间排序  │
│  - 调用 AIS 提交          │
│  - 更新 DB 状态           │
└──────────────────────────┘
    │
    ▼ (AIS 回调)
┌──────────────────────────┐
│  update_experiment_run   │  ← 原有回调接口（不变）
│  - 更新状态              │
│  - 触发后续任务           │
└──────────────────────────┘
```

---

## 3. 数据库改动

### 3.1 `compass_experiment_runs` 表新增字段

表已经包含以下字段（DDL 已执行）：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `gpu_allocation_detail` | TEXT | NULL | GPU 分配明细 JSON，如 `[{"quota_id":1,"quota_type":"dedicated","team_name":"SFT","gpu_count":8}]` |
| `priority` | INT | 0 | 排队优先级 1-10，值越大越优先；0 表示未排队 |
| `queued_at` | TIMESTAMP | NULL | 入队时间（仅排队状态有值） |
| `team_id` | BIGINT UNSIGNED | 0 | 关联 `compass_admin_teams.id` |

已有索引：
```sql
KEY `idx_queue_dispatch` (`experiment_run_status`, `priority`, `queued_at`)
```

### 3.2 ExperimentRun ORM Model 改动

**文件**: `app/infra/db/models/experiment_run.py`

需要在 `ExperimentRunBase` 中新增以下字段：

```python
gpu_allocation_detail: Optional[str] = Field(
    default=None,
    sa_column=Column(
        "gpu_allocation_detail",
        TEXT(collation="utf8mb4_general_ci"),
        nullable=True,
        comment="GPU allocation detail JSON",
    ),
    description="GPU 分配明细 JSON",
)

priority: int = Field(
    default=0,
    sa_column=Column(
        Integer,
        nullable=False,
        server_default=text("0"),
        comment="Queue priority 1-10, higher=more urgent, 0=not queued",
    ),
    description="排队优先级",
)

queued_at: Optional[datetime] = Field(
    default=None,
    sa_column=Column(
        TIMESTAMP,
        nullable=True,
        comment="Enqueue time",
    ),
    description="入队时间",
)

team_id: int = Field(
    default=0,
    sa_column=Column(
        BIGINT(unsigned=True),
        nullable=False,
        server_default=text("0"),
        comment="Team ID",
    ),
    description="团队 ID",
)
```

同时在 `ExperimentRun` 的 `__table_args__` 中添加索引：

```python
Index("idx_queue_dispatch", "experiment_run_status", "priority", "queued_at"),
```

### 3.3 ExperimentRunStatus 扩展

新增 `QUEUED = 5` 状态，明确区分"排队中"和"已提交到 AIS 等待调度"：

| 状态值 | 名称 | 含义 |
|--------|------|------|
| 0 | WAITING | 已提交到 AIS，等待 AIS 调度（含义不变） |
| 1 | RUNNING | AIS 运行中 |
| 2 | COMPLETED | 已完成 |
| 3 | FAILED | 失败 |
| 4 | STOPPED | 已停止 |
| **5** | **QUEUED** | **排队中，尚未提交到 AIS（新增）** |

**ORM 改动**（`app/infra/db/models/experiment_run.py`）：

```python
class ExperimentRunStatus(IntEnum):
    WAITING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    STOPPED = 4
    QUEUED = 5      # 新增：排队中，尚未提交到 AIS
```

**新增状态的优势**：
1. 查询排队实验只需 `WHERE status = 5`，无需额外判断 `ais_experiment_run_id`
2. 现有所有基于 `status = 0` 的逻辑（AIS 回调、`get_experiment_run` 中的 `started_at` 更新等）完全不受影响
3. 前端可直接根据 status 值渲染不同的 UI 状态（排队中 vs 等待 AIS 调度）
4. 统计查询、日志分析更清晰，不存在隐式子状态

**终态集合**：`{COMPLETED(2), FAILED(3), STOPPED(4)}`（不变）
**活跃状态集合**：`{QUEUED(5), WAITING(0), RUNNING(1)}`（新增 QUEUED）

---

## 4. 模块设计

### 4.1 模块一：实验提交 API 改造

**文件**: `app/services/experiments/experiment_run_service.py`

#### 改动范围

`create_experiment_run()` 方法改造：

**保留的逻辑**（不变）：
1. 查找 Experiment / Framework
2. 构建 metadata JSON（image_address, suit_id, gpu_num 等）
3. 构建 base_model_snapshot
4. 构建 output_model_snapshot
5. LLaMA Factory YAML 预检
6. Megatron 配置校验
7. 构建 training_config（`_rewrite_training_config`）
8. 构建 dataset_list（`_build_dataset_list_json`）
9. WandB 配置注入

**移除的逻辑**：
- ~~`_ais_create_run()`~~ — 不再在提交时调用 AIS CLI

**新增的逻辑**：
- 写入 `team_id`（从请求参数获取）
- 写入 `priority`（从请求参数获取，默认 5）
- 写入 `queued_at`（当前时间）
- 写入 `gpu_allocation_detail`（初始为空，由调度器填充）
- `ais_experiment_run_id` 留空（""），等调度器提交后回填
- `experiment_run_status` 设为 `QUEUED(5)`

**注意**：`_rewrite_training_config` 中使用了 `ais_run_id`（模板变量 `{exp_run_id}`），异步提交时尚无 `ais_run_id`。处理方式：
- 在 `_rewrite_training_config` 中**暂时使用占位符** `__PENDING_RUN_ID__`
- 在调度器实际提交获得 `ais_run_id` 后，**replace 回填**并更新 `training_config_list` 字段

#### Schema 改动

**文件**: `app/schemas/experiment.py`

`CreateExperimentRunRequest` 新增字段：

```python
team_id: int = 0                    # 团队 ID
priority: int = Field(default=5, ge=1, le=10)  # 排队优先级
```

`CreateExperimentRunResponse` 改动：

```python
class CreateExperimentRunResponse(BaseModel):
    ais_experiment_id: str
    ais_run_id: str         # 异步模式下返回空字符串 ""
    run_id: int             # 新增：内部 run ID，用于前端轮询状态
    status: int             # 5 = QUEUED（排队中）
    output_model_ids: List[str] = []
```

#### 返回值变化

改造前返回：`ais_run_id=AIS分配的ID`
改造后返回：`ais_run_id=""`, `run_id=内部数据库ID`

前端需要适配：用 `run_id` 替代 `ais_run_id` 作为后续状态查询的标识。

---

### 4.2 模块二：队列调度任务

**新增文件**: `app/services/experiments/experiment_queue_dispatcher.py`

#### 4.2.1 注册为定时任务

使用现有的 `task_registry` + `task_scheduler` 基础设施：

```python
from app.services.task_registry import register_task

@register_task("experiment_queue.dispatch", description="Dispatch queued experiments to AIS")
async def dispatch_queued_experiments(payload: dict) -> dict:
    ...
```

在数据库 `compass_admin_scheduled_task` 表中创建一条 interval 类型的定时任务记录：

```sql
INSERT INTO compass_admin_scheduled_task (
    task_name, task_type, task_description, task_function,
    schedule_type, schedule_value,
    enabled, timeout_seconds
) VALUES (
    'experiment-queue-dispatch',
    'experiment_queue',
    'Dispatch queued experiments based on team GPU quota',
    'experiment_queue.dispatch',
    'interval', '30',   -- 每 30 秒轮询一次
    1, 120              -- 超时 120 秒
);
```

#### 4.2.2 核心调度流程

```python
async def dispatch_queued_experiments(payload: dict) -> dict:
    """
    核心调度逻辑，每次轮询执行一轮完整的调度。
    """
    async with AsyncSessionLocal() as session:
        dispatcher = ExperimentQueueDispatcher(session)
        result = await dispatcher.dispatch()
        await session.commit()
        return result
```

#### 4.2.3 调度器类设计

```python
class ExperimentQueueDispatcher:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def dispatch(self) -> dict:
        """一轮完整的调度流程"""
        submitted_count = 0
        skipped_count = 0

        # ═══ Phase 1: Team Dedicated Quota 调度 ═══
        teams = await self._get_all_teams_with_dedicated_quota()
        
        for team in teams:
            team_id = team["team_id"]
            dedicated_total = team["dedicated_gpu_quota"]

            # 2.1 获取当前 team 的活跃实验
            active_runs = await self._get_active_runs_by_team(team_id)

            # 2.1.1 计算已占用的 dedicated quota
            dedicated_used = self._calc_dedicated_usage(active_runs)

            # 2.1.2 获取排队中的实验
            queued_runs = self._filter_queued_runs(active_runs)

            # 2.2 遍历排队实验
            for run in queued_runs:
                gpu_needed = self._get_gpu_needed(run)
                dedicated_remaining = dedicated_total - dedicated_used

                # 2.2.1 dedicated 是否够用
                if gpu_needed <= dedicated_remaining:
                    # 2.2.2 使用 dedicated quota 提交
                    await self._submit_run(
                        run,
                        allocation=[{
                            "quota_type": "dedicated",
                            "gpu_count": gpu_needed,
                            "team_id": team_id,
                        }],
                    )
                    dedicated_used += gpu_needed
                    submitted_count += 1
                else:
                    # 2.2.3 dedicated 不够，跳过该 team 的剩余实验
                    break

        # ═══ Phase 2: Shared + Dedicated 混合调度 ═══
        
        # 2.3 获取所有活跃实验（全局）
        all_active_runs = await self._get_all_active_runs()
        
        # 2.4 计算 shared quota 使用量和余量
        shared_total = await self._get_total_shared_quota()
        shared_used = self._calc_shared_usage(all_active_runs)
        shared_remaining = shared_total - shared_used

        # 2.5 获取所有排队中的实验（全局，按 priority DESC, queued_at ASC 排序）
        all_queued_runs = await self._get_all_queued_runs()

        # 需要重新计算各 team 的 dedicated 余量（Phase 1 可能已经消耗了一些）
        team_dedicated_remaining = await self._calc_all_team_dedicated_remaining()

        # 2.6 遍历所有排队实验
        for run in all_queued_runs:
            gpu_needed = self._get_gpu_needed(run)
            run_team_id = run.team_id

            # 2.6.1 获取该实验所在 team 的 dedicated 余量
            team_ded_remaining = team_dedicated_remaining.get(run_team_id, 0)

            # 2.6.2 可用 GPU = team dedicated 余量 + shared 余量
            total_available = team_ded_remaining + shared_remaining

            # 2.6.3 判断是否够用
            if gpu_needed <= total_available:
                # 构建混合分配方案
                allocation = self._build_mixed_allocation(
                    gpu_needed, team_ded_remaining, shared_remaining, run_team_id
                )
                await self._submit_run(run, allocation=allocation)

                # 更新余量
                ded_used_this_run = min(gpu_needed, team_ded_remaining)
                shared_used_this_run = gpu_needed - ded_used_this_run
                team_dedicated_remaining[run_team_id] = team_ded_remaining - ded_used_this_run
                shared_remaining -= shared_used_this_run
                submitted_count += 1
            else:
                # 2.6.3.2 不够用，退出整个循环
                break

        return {
            "submitted": submitted_count,
            "skipped": skipped_count,
        }
```

#### 4.2.4 关键子方法说明

```python
async def _get_all_teams_with_dedicated_quota(self) -> list[dict]:
    """
    查询 compass_admin_team_quotas 表，获取所有 quota_type='dedicated' 的 team 及其 GPU 配额。
    返回: [{"team_id": 1, "team_name": "SFT", "dedicated_gpu_quota": 64, "ais_project_id": "..."}, ...]
    """

async def _get_active_runs_by_team(self, team_id: int) -> list[ExperimentRun]:
    """
    获取指定 team 的活跃实验：status IN (QUEUED, WAITING, RUNNING)
    排除终态：COMPLETED, FAILED, STOPPED
    """

def _filter_queued_runs(self, runs: list[ExperimentRun]) -> list[ExperimentRun]:
    """
    从活跃实验中筛选排队中的实验：
    status == QUEUED(5)
    按 priority DESC, queued_at ASC 排序
    """

def _calc_dedicated_usage(self, runs: list[ExperimentRun]) -> int:
    """
    计算 runs 中占用 dedicated quota 的 GPU 总数。
    从 gpu_allocation_detail JSON 中提取 quota_type=='dedicated' 的 gpu_count 之和。
    仅统计 status IN (WAITING, RUNNING) 的实验，QUEUED 状态不计入占用。
    """

def _calc_shared_usage(self, runs: list[ExperimentRun]) -> int:
    """
    计算全局已占用的 shared quota GPU 总数。
    从 gpu_allocation_detail JSON 中提取 quota_type=='shared' 的 gpu_count 之和。
    """

def _get_gpu_needed(self, run: ExperimentRun) -> int:
    """
    从 experiment_run_metadata JSON 中获取所需 GPU 数量。
    = metadata["gpu_num"] * metadata["instances"]
    """

async def _submit_run(self, run: ExperimentRun, allocation: list[dict]) -> None:
    """
    实际提交实验到 AIS：
    1. 调用 _ais_create_run() 获取 ais_run_id
    2. 回填 ais_experiment_run_id
    3. 回填 gpu_allocation_detail
    4. 回填 training_config_list 中的 __PENDING_RUN_ID__ → 真实 ais_run_id
    5. 更新 experiment_run_status: QUEUED(5) → WAITING(0)
    """

def _build_mixed_allocation(
    self, gpu_needed: int, ded_remaining: int, shared_remaining: int, team_id: int
) -> list[dict]:
    """
    构建混合 GPU 分配方案：
    - 优先使用 dedicated（如果有余量）
    - 不足部分使用 shared
    
    示例输出:
    [
        {"quota_type": "dedicated", "gpu_count": 8, "team_id": 1},
        {"quota_type": "shared", "gpu_count": 16, "team_id": 0},
    ]
    """
```

---

### 4.3 模块三：Quota 查询与计算

**新增文件**: `app/services/experiments/quota_service.py`

```python
class QuotaService:
    """GPU 配额查询与计算"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_all_teams_with_dedicated_quota(self) -> list[dict]:
        """查询所有 team 的 dedicated GPU 配额"""
        # SELECT tq.team_id, t.team_name, tq.gpu_quota, tq.ais_project_id
        # FROM compass_admin_team_quotas tq
        # JOIN compass_admin_teams t ON tq.team_id = t.id
        # WHERE tq.quota_type = 'dedicated' AND t.team_status = 'active'

    async def get_total_shared_quota(self) -> int:
        """查询所有 shared quota 的 GPU 总和"""
        # SELECT SUM(gpu_quota)
        # FROM compass_admin_team_quotas
        # WHERE quota_type = 'shared'

    async def get_team_dedicated_quota(self, team_id: int) -> int:
        """查询指定 team 的 dedicated GPU 配额"""
        # SELECT gpu_quota
        # FROM compass_admin_team_quotas
        # WHERE team_id = ? AND quota_type = 'dedicated'
```

---

### 4.4 模块四：AIS 提交逻辑抽取

**文件**: `app/services/experiments/experiment_run_service.py`

将现有的 `_ais_login()` 和 `_ais_create_run()` 方法改为**可独立调用**（不依赖 `self.session`），以便调度器复用。

方案：将 AIS CLI 相关方法提取到模块级函数或独立类：

```python
# app/services/experiments/ais_cli.py  (新文件)

async def ais_login() -> None:
    """执行 ais login 命令"""
    ...

async def ais_create_run(
    ais_project_id: str,
    ais_experiment_id: str,
    run_name: str,
    run_description: str,
    entrypoint: str,
    image_address: str = None,
    suit_id: str = None,
    file_system_id: str = None,
    instances: int = None,
    shm: int = None,
) -> str:
    """执行 ais training create run，返回 ais_run_id"""
    ...

async def ais_stop_run(
    ais_project_id: str,
    ais_experiment_id: str,
    ais_experiment_run_id: str,
) -> None:
    """执行 ais training stop run"""
    ...
```

---

## 5. 接口改动

### 5.1 实验提交接口（改造）

```
POST /api/v1/experiments/{ais_experiment_id}/runs
```

**请求变化**：

| 字段 | 变化 | 说明 |
|------|------|------|
| `team_id` | 新增，必填 | 关联 team |
| `priority` | 新增，可选 | 默认 5，范围 1-10 |

**响应变化**：

| 字段 | 变化 | 说明 |
|------|------|------|
| `ais_run_id` | 异步模式下返回 `""` | 提交后回填 |
| `run_id` | 新增 | 内部 DB 主键，前端用于查询状态 |
| `status` | 不变 | 5 = QUEUED |

**行为变化**：
- 不再调用 AIS CLI
- `ais_experiment_run_id` 在 DB 中留空
- 记录 `queued_at` 和 `priority`
- 立即返回，响应时间从 5-15 秒降至 <1 秒

### 5.2 实验状态查询接口（扩展）

现有接口不变，增加排队信息的返回：

```
GET /api/v1/experiments/{ais_experiment_id}/runs/{run_id}/detail
```

**响应扩展字段**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `queue_position` | int? | 排队位置（仅 QUEUED 状态时返回） |
| `gpu_allocation_detail` | list? | GPU 分配明细 |
| `priority` | int | 排队优先级 |
| `team_id` | int | 所属团队 |
| `team_name` | str? | 团队名称 |

### 5.3 停止实验接口（适配）

```
POST /api/v1/experiments/runs/{run_id}/stop
```

**行为扩展**：
- 如果实验尚在排队（`status == QUEUED(5)`），直接将状态改为 `STOPPED(4)`，不调用 AIS CLI
- 如果实验已提交到 AIS（`status == WAITING(0) 或 RUNNING(1)`），保持原有 stop 逻辑

### 5.4 新增：队列状态概览接口

```
GET /api/v1/experiments/queue/status
```

**响应**：

```json
{
  "total_queued": 12,
  "teams": [
    {
      "team_id": 1,
      "team_name": "SFT",
      "dedicated_quota": 64,
      "dedicated_used": 48,
      "dedicated_remaining": 16,
      "queued_count": 3
    }
  ],
  "shared_quota": 128,
  "shared_used": 96,
  "shared_remaining": 32
}
```

---

## 6. 详细流程

### 6.1 实验提交流程

```
前端提交 → POST /experiments/runs
                │
                ├─ 校验 Experiment / Framework 存在
                ├─ 构建 metadata JSON
                ├─ 构建 base_model_snapshot
                ├─ 构建 output_model_snapshot
                ├─ LLaMA Factory / Megatron 配置校验
                ├─ _rewrite_training_config(ais_run_id="__PENDING_RUN_ID__")
                ├─ _build_dataset_list_json()
                │
                ├─ 写入 compass_experiment_runs:
                │     ais_experiment_run_id = ""
                │     experiment_run_status = 5 (QUEUED)
                │     team_id = request.team_id
                │     priority = request.priority (默认 5)
                │     queued_at = NOW()
                │     gpu_allocation_detail = NULL
                │
                └─ 返回 {run_id, ais_run_id="", status=5}
```

### 6.2 队列调度流程

```
定时触发（每 30 秒）
    │
    ▼
Phase 1: Team Dedicated Quota 调度
    │
    ├─ 1. 查询所有 team + dedicated quota
    │     SELECT tq.team_id, tq.gpu_quota
    │     FROM compass_admin_team_quotas tq
    │     WHERE tq.quota_type = 'dedicated'
    │
    ├─ 2. 按 team 循环:
    │     ├─ 2.1 查询 team 活跃实验 (status IN 5,0,1)
    │     │     ├─ 2.1.1 从 gpu_allocation_detail 统计 dedicated 占用（仅 status IN 0,1）
    │     │     └─ 2.1.2 筛选排队实验 (status=5)
    │     │
    │     └─ 2.2 遍历排队实验（按 priority DESC, queued_at ASC）:
    │           ├─ 2.2.1 计算 dedicated 余量
    │           ├─ 2.2.2 够用 → 用 dedicated 提交，status 5→0 → continue
    │           └─ 2.2.3 不够 → break（结束该 team）
    │
    ▼
Phase 2: Shared + Dedicated 混合调度
    │
    ├─ 2.3 查询所有活跃实验 (全局, status IN 5,0,1)
    ├─ 2.4 统计 shared 占用（仅 status IN 0,1），计算 shared 余量
    ├─ 2.5 查询所有排队实验 (全局, status=5)
    │       按 priority DESC, queued_at ASC 排序
    │
    └─ 2.6 遍历排队实验:
          ├─ 2.6.1 获取该 team 的 dedicated 余量（可能为 0）
          ├─ 2.6.2 可用 = dedicated 余量 + shared 余量
          ├─ 2.6.3.1 够用 → 混合 quota 提交:
          │     • dedicated > 0 → 优先消耗 dedicated
          │     • 剩余用 shared
          │     • 更新 shared_remaining
          │     → continue
          └─ 2.6.3.2 不够 → break（退出调度）
```

### 6.3 单个实验的 AIS 提交流程（_submit_run）

```
调度器调用 _submit_run(run, allocation)
    │
    ├─ 1. 从 run 的 metadata/config 中提取 AIS CLI 参数
    ├─ 2. 调用 ais_login()
    ├─ 3. 调用 ais_create_run() → 获取 ais_run_id
    │
    ├─ 4. 更新 compass_experiment_runs:
    │     SET ais_experiment_run_id = ais_run_id
    │         experiment_run_status = 0 (QUEUED → WAITING)
    │         gpu_allocation_detail = JSON(allocation)
    │         training_config_list = REPLACE('__PENDING_RUN_ID__', ais_run_id)
    │
    └─ 5. 失败处理:
          若 AIS 调用失败:
            SET experiment_run_status = 3 (FAILED)
                failure_analysis = {"error": "AIS submission failed: ..."}
```

---

## 7. 状态流转

```
                  ┌─────────────┐
                  │   提交 API   │
                  └──────┬──────┘
                         ▼
              ┌──────────────────┐
              │ QUEUED (5)       │  ← 排队中，尚未提交到 AIS
              │ ais_run_id = ""  │
              │ queued_at = NOW  │
              └──────┬───────────┘
                     │ 调度器提交（调用 AIS CLI）
                     ▼
              ┌──────────────────┐
              │ WAITING (0)      │  ← 已提交到 AIS，等待 AIS 调度
              │ ais_run_id ≠ ""  │
              │ gpu_alloc ≠ NULL │
              └──────┬───────────┘
                     │ AIS 首次拉取 (get_experiment_run)
                     ▼
              ┌──────────────────┐
              │ RUNNING (1)      │  ← 运行中
              └───┬──────┬───────┘
                  │      │
         完成成功 │      │ 失败
                  ▼      ▼
        ┌──────────┐  ┌──────────┐
        │COMPLETED │  │ FAILED   │
        │   (2)    │  │   (3)    │
        └──────────┘  └──────────┘

        ※ 任意非终态（QUEUED/WAITING/RUNNING）均可被 stop → STOPPED(4)
        ※ QUEUED → STOPPED 时不调用 AIS CLI（因为尚未提交）
```

---

## 8. 关键实现细节

### 8.1 幂等性保障

- 调度器每次轮询只处理 `status == QUEUED(5)` 的排队实验
- 提交成功后将状态改为 `WAITING(0)` 并回填 `ais_experiment_run_id`，下次轮询自动跳过
- 通过数据库事务保证不会重复提交同一个实验

### 8.2 并发安全

- 利用现有 task_scheduler 的分布式锁机制（`UPDATE ... WHERE` 原子操作）
- 同一时刻只有一个 replica 执行调度任务
- 调度器内部对每个 run 的操作是串行的

### 8.3 GPU 需求计算

从 `experiment_run_metadata` JSON 中提取：

```python
gpu_needed = metadata.get("gpu_num", 1) * metadata.get("instances", 1)
```

其中 `gpu_num` 在创建时从 `suit_id` 映射而来（见 `_SUIT_GPU_MAP`）。

### 8.4 排序规则

排队实验的处理顺序：

```sql
ORDER BY priority DESC, queued_at ASC
```

即：优先级高的先处理，同等优先级按入队时间先进先出。

### 8.5 training_config 中的 ais_run_id 占位符

部分 training_config 的内容中包含模板变量 `{exp_run_id}`，在 `_rewrite_training_config` 阶段被替换为 `ais_run_id`。异步模式下的处理：

1. 提交时：`_rewrite_training_config(ais_run_id="__PENDING_RUN_ID__")`
2. 调度器提交后获得真实 `ais_run_id`：
   ```python
   new_config = run.training_config_list.replace("__PENDING_RUN_ID__", real_ais_run_id)
   ```
3. 更新 DB 的 `training_config_list` 字段

### 8.6 已排队实验的 stop 处理

```python
async def stop_experiment_run(self, run_id: int):
    run = ...
    if run.experiment_run_status == ExperimentRunStatus.QUEUED:
        # 尚未提交到 AIS，直接标记停止
        update_data = {
            "experiment_run_status": 4,  # STOPPED
            "completed_at": now,
        }
        # 不调用 AIS CLI
    else:
        # 已提交到 AIS（WAITING/RUNNING），走原有逻辑
        ...
```

### 8.7 调度失败处理

当 AIS CLI 调用失败时：

```python
try:
    ais_run_id = await ais_create_run(...)
except Exception as e:
    logger.error("AIS submission failed for run_id=%d: %s", run.id, e)
    # 方案一：标记失败，不再重试
    await run_repo.update_by_id(run.id, {
        "experiment_run_status": ExperimentRunStatus.FAILED,
        "completed_at": datetime.now(),
        "failure_analysis": json.dumps({
            "status": "failed",
            "summary": f"AIS submission failed: {e}",
        }),
    })
    # 方案二（可选）：保持 WAITING，下次轮询重试（需要加 max_retry 计数器）
```

建议初期使用**方案一**（失败即终态），后续可加重试逻辑。

---

## 9. 配置项

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `QUEUE_DISPATCH_INTERVAL_SEC` | 30 | 调度器轮询间隔（秒） |
| `QUEUE_DISPATCH_TIMEOUT_SEC` | 120 | 单次调度超时时间（秒） |

---

## 10. 实现步骤（建议优先级）

### Step 1: ORM 模型更新
- 在 `ExperimentRunBase` 中添加 `gpu_allocation_detail`, `priority`, `queued_at`, `team_id` 字段
- 在 `ExperimentRunStatus` 中添加 `QUEUED = 5`
- 添加 `idx_queue_dispatch` 索引

### Step 2: Schema 更新
- `CreateExperimentRunRequest` 添加 `team_id`, `priority`
- `CreateExperimentRunResponse` 添加 `run_id`
- `ExperimentRunFullDetail` 添加排队相关字段

### Step 3: AIS CLI 逻辑抽取
- 新建 `app/services/experiments/ais_cli.py`
- 将 `_ais_login`, `_ais_create_run`, `_ais_stop_run` 提取为模块级函数
- `ExperimentRunService` 改为调用抽取后的函数

### Step 4: 改造 `create_experiment_run`
- 移除 `_ais_create_run()` 调用
- 使用占位符处理 `training_config`
- 写入排队相关字段
- 调整返回值

### Step 5: Quota 服务
- 新建 `app/services/experiments/quota_service.py`
- 实现 dedicated/shared quota 查询

### Step 6: 队列调度器
- 新建 `app/services/experiments/experiment_queue_dispatcher.py`
- 实现两阶段调度逻辑
- 注册为定时任务

### Step 7: stop 接口适配
- 适配排队中实验的 stop 操作

### Step 8: 队列状态接口
- 新增 `GET /api/v1/experiments/queue/status`

### Step 9: 前端适配
- 提交后使用 `run_id` 作为查询标识
- 展示排队状态、队列位置、GPU 分配详情

---

## 11. 文件变更清单

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| `app/infra/db/models/experiment_run.py` | 修改 | 添加 4 个新字段 + 索引 |
| `app/schemas/experiment.py` | 修改 | Request/Response 新增字段 |
| `app/services/experiments/experiment_run_service.py` | 修改 | 移除同步 AIS 调用，改为入队 |
| `app/services/experiments/ais_cli.py` | **新增** | AIS CLI 抽取为独立模块 |
| `app/services/experiments/quota_service.py` | **新增** | GPU 配额查询与计算 |
| `app/services/experiments/experiment_queue_dispatcher.py` | **新增** | 队列调度任务核心逻辑 |
| `app/routers/api/experiments.py` | 修改 | 适配新返回值，新增队列状态接口 |

---

## 12. 风险与注意事项

1. **向后兼容**：前端需要适配新的返回值（`ais_run_id=""` 和新增的 `run_id`），以及新状态码 `QUEUED=5`，建议灰度切换
2. **training_config 占位符**：确保 `__PENDING_RUN_ID__` 不会与用户输入冲突
3. **AIS 回调兼容**：AIS 平台通过 `ais_experiment_run_id` 回调更新状态，QUEUED 状态的实验 `ais_experiment_run_id` 为空，AIS 不会回调；只有进入 WAITING(0) 后才会被 AIS 感知
4. **调度器重启**：调度器是无状态的，基于 DB 中 `status=5` 重新调度，重启不会丢失队列
5. **配额计算时效**：配额数据来自 `compass_admin_team_quotas` 表，管理员修改配额后下次轮询即生效
6. **单次调度锁**：依赖现有 task_scheduler 的分布式锁，不会并发调度
7. **活跃实验查询适配**：现有列表页/统计接口中查询"活跃实验"的逻辑需要将 `QUEUED(5)` 纳入活跃状态集合，避免排队中的实验在列表中消失
