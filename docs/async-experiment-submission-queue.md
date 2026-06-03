# 实验提交异步化技术方案

## 1. 背景与目标

当前 `astrolabe-server` 的实验提交链路在 `ExperimentRunService.create_experiment_run()` 中同步完成 AIS 提交：

1. 查 `compass_experiments` 和 `compass_frameworks`。
2. 构建 run metadata、模型快照、dataset JSON。
3. 做 LLaMA Factory / Megatron 配置预检。
4. 直接执行 `ais training create run`。
5. 拿到 AIS `runId` 后 rewrite training config。
6. 创建 `compass_experiment_runs` 记录。

新目标是保留旧接口和绝大多数旧校验、快照、配置处理逻辑，但把 AIS 提交改成异步调度：

- 用户提交实验时只创建 Compass run 记录并入队，立即返回。
- 队列直接使用 `compass_experiment_runs` 表，不新增独立 queue table。
- 定时任务轮询 `compass_experiment_runs`，按 team dedicated quota 和 shared quota 两阶段分配资源。
- 只有拿到 quota 的实验才调用 AIS submit。
- quota 占用以 `compass_experiment_runs.gpu_allocation_detail` 为事实源。

本方案基于当前代码结构：

| 当前文件 | 现状 | 改造方向 |
|---|---|---|
| `app/routers/api/experiments.py` | `POST /api/v1/experiments/{ais_experiment_id}/runs` 调用同步 create | 路径不变，返回改为已入队 |
| `app/services/experiments/experiment_run_service.py` | create 中直接 `_ais_create_run()` | 拆成 prepare queued run 和 dispatch queued run |
| `app/infra/db/models/experiment_run.py` | ORM 尚未包含 `gpu_allocation_detail`、`priority`、`queued_at`、`team_id` | 补齐 ORM 字段和索引定义 |
| `app/repositories/experiment_run_repository.py` | 只有普通 CRUD/统计 | 增加队列查询、active usage、状态保护的预留/回滚/提交成功/失败方法 |
| `app/infra/db/models/compass_team.py` | 已有 team/quota 模型 | 作为 dedicated/shared quota 来源 |
| `app/services/task_scheduler.py` | 已有 DB 定时任务调度框架 | 注册 `experiment_queue.dispatch` 定时任务 |

## 2. 核心设计决策

### 2.1 使用显式内部状态表达队列状态

建议扩展 `experiment_run_status`，新增两个内部状态：

| 状态 | 值 | 是否占 quota | 说明 |
|---|---:|---:|---|
| `QUEUED` | `-1` | 否 | 已入队，等待资源调度 |
| `DISPATCHING` | `-2` | 是 | 调度器已 CAS 预留 quota，正在调用 AIS |
| `WAITING` | `0` | 是 | 已提交 AIS，等待 AIS 启动 |
| `RUNNING` | `1` | 是 | AIS 正在运行 |
| `COMPLETED` | `2` | 否 | 执行完成 |
| `FAILED` | `3` | 否 | 执行失败 |
| `STOPPED` | `4` | 否 | 手动停止或取消排队；当前代码已有 |

新增状态比用 `ais_experiment_run_id=''`、`queued_at`、`gpu_allocation_detail` 组合判断更好：

- 查询条件更清晰，queued / dispatching / AIS waiting 不会混在 `status=0` 里。
- CAS 条件更简单：`-1 -> -2 -> 0` 是明确状态机。
- 历史脏数据不容易被误判为队列数据。
- 调度失败、取消排队、stale 超时失败兜底都有明确状态边界。

兼容策略：`QUEUED=-1` 和 `DISPATCHING=-2` 只作为服务端内部状态；面向旧实验列表和详情 API 时统一映射为 `WAITING=0`。队列管理接口可以返回真实内部状态和 `queue_state`。

### 2.2 不新增 `gpu_required` 字段

用户给出的表结构已经新增：

- `gpu_allocation_detail`
- `priority`
- `queued_at`
- `team_id`

因此不再要求新增 `gpu_required` 物理列。调度时从 `experiment_run_metadata` 计算需求：

```text
gpu_required = metadata.gpu_num * metadata.instances
```

其中 `gpu_num` 已由当前 `create_experiment_run()` 根据 `suit_id` 解析，`instances` 已在 metadata 中保存。无法解析或结果小于等于 0 时，应在提交阶段直接返回 422，不进入队列。

### 2.3 `gpu_allocation_detail` 是资源占用事实

`gpu_allocation_detail` 保存实际分配明细：

```json
[
  {
    "quota_id": 1,
    "quota_type": "dedicated",
    "team_id": 12,
    "team_name": "SFT",
    "gpu_count": 8
  },
  {
    "quota_id": 9,
    "quota_type": "shared",
    "team_id": 0,
    "team_name": "Shared",
    "gpu_count": 4
  }
]
```

资源统计只解析 active occupying runs 的该字段：

```text
occupying = experiment_run_status IN (-2,0,1)
            AND gpu_allocation_detail IS NOT NULL
```

终态 run 不占资源，但保留 `gpu_allocation_detail` 用于审计。

## 3. 模块划分

### 3.1 实验模块

位置：`app/services/experiments/experiment_run_service.py`

职责：

- 保留当前 create 入口中的校验、快照、dataset 解析、metadata 构建。
- 创建 queued run 记录。
- 调度器拿到 quota 后，消费 queued run 并提交 AIS。
- AIS submit 成功后，用真实 AIS run id rewrite training config 并更新原 run 记录。

建议拆分方法：

| 方法 | 职责 |
|---|---|
| `_prepare_experiment_run_draft(payload)` | 从当前 create 中抽出 AIS submit 前所有逻辑，返回入队所需数据 |
| `_create_queued_run(draft, priority)` | 创建 `compass_experiment_runs` queued 记录 |
| `_dispatch_queued_run(run_id, allocation)` | 读取 queued run，调用 AIS，rewrite config，更新为 AIS waiting |
| `_ais_create_run_from_run_record(run, framework, metadata)` | 替代当前基于 request payload 的 `_ais_create_run()` |

当前 create 中这些逻辑保持在提交请求同步阶段执行：

- `ExperimentRepository.get_by_ais_experiment_id()`
- `FrameworkRepository.get_by_framework_name_and_type()`
- suit 到 `gpu_num/gpu_type` 的解析
- `base_model_snapshot` / `output_model_snapshot`
- LLaMA Factory preflight
- Megatron validator
- WandB / auto eval metadata
- Megatron SFT runtime requirements 推断
- `_build_dataset_list_json()`

这些逻辑移到调度消费阶段：

- `_ais_create_run()`
- `_rewrite_training_config(..., ais_run_id, ...)`
- LLaMA Factory 从 rewrite 后 YAML 回填 `output_model_path`

### 3.2 队列模块

建议新增：`app/services/experiment_queue_service.py`

职责：

- 查询 queued / dispatching run。
- 调整 priority。
- 取消排队。
- stale dispatching 失败兜底。

队列排序：

```sql
ORDER BY priority DESC, queued_at ASC, id ASC
```

队列模块只维护 run 表中的队列字段，不调用 AIS，不计算 quota。

### 3.3 资源分配模块

建议新增：`app/services/experiment_resource_allocation_service.py`

职责：

- 获取 active team 列表。
- 获取每个 team 的 dedicated quota。
- 获取 shared quota。
- 解析 active runs 的 `gpu_allocation_detail`，计算 dedicated/shared 已用量。
- 按两阶段策略输出 allocation plan。

quota 来源：

- dedicated：`compass_admin_team_quotas.quota_type='dedicated'`，按 `team_id` 聚合。
- shared：`compass_admin_team_quotas.quota_type='shared'`，按 project 聚合。建议每个 AIS project 只维护一条 shared quota；如果已有多条，则调度口径使用 sum。

### 3.4 调度任务模块

建议新增：`app/services/experiments/experiment_queue_dispatch_task.py`

职责：

- 注册 task scheduler 函数。
- 按固定 interval 执行一次队列调度。
- 串联队列模块、资源分配模块和实验模块。

使用现有 `task_scheduler` 的 DB 任务锁，避免多实例同时跑同一调度任务。仍需 run 级 CAS，避免用户取消、手工修复、任务超时重试时覆盖状态。

注册方式：

```python
@register_task(
    "experiment_queue.dispatch",
    description="Dispatch queued experiment runs by dedicated/shared GPU quota",
)
async def dispatch_experiment_queue(payload: Optional[dict] = None) -> None:
    ...
```

并在 `app/services/task_scheduler.py` 的 import 列表中加入该模块。

## 4. 提交实验流程

旧接口保持：

```text
POST /api/v1/experiments/{ais_experiment_id}/runs
```

新流程：

```text
User
  -> POST old create run API
  -> ExperimentRunService.create_experiment_run(payload)
     -> validate experiment/framework
     -> build metadata/snapshots/dataset/config template
     -> resolve creator team_id
     -> create compass_experiment_runs queued row
     -> return immediately
```

queued row 写入规则：

| 字段 | 值 |
|---|---|
| `ais_project_id` | request 原值 |
| `ais_experiment_id` | request 原值 |
| `ais_experiment_run_id` | `''` |
| `experiment_id` | `compass_experiments.id` |
| `entrypoint_id` | `compass_frameworks.id` |
| `experiment_run_name` | request `run_name` |
| `run_description` | request `run_description` |
| `dataset_list` | 已解析 JSON |
| `training_config_list` | AIS run id rewrite 前的模板 JSON |
| `experiment_run_metadata` | image/suit/filesystem/instances/shm/gpu_num/gpu_type 等 metadata |
| `team_id` | `creator` 对应 `compass_admin_user.team_id` |
| `priority` | request priority，默认 5，范围 1-10 |
| `queued_at` | 当前时间 |
| `gpu_allocation_detail` | `NULL` |
| `experiment_run_status` | `-1` (`QUEUED`) |

响应兼容旧结构，新增可选字段：

```python
class CreateExperimentRunResponse(BaseModel):
    ais_experiment_id: str
    ais_run_id: str              # 入队时为空字符串
    status: int                  # 仍返回 0
    output_model_ids: list[str] = []
    queue_id: Optional[int] = None
    run_id: Optional[int] = None
```

示例：

```json
{
  "ais_experiment_id": "341433",
  "ais_run_id": "",
  "status": 0,
  "output_model_ids": [],
  "queue_id": 99990531,
  "run_id": 99990531
}
```

## 5. 队列调度流程

### 5.1 调度入口

定时任务建议配置：

```sql
INSERT IGNORE INTO compass_admin_scheduled_task
  (task_name, task_type, task_description, task_function,
   schedule_type, schedule_value, task_payload, enabled, timeout_seconds,
   next_run_at, created_by, ctime, mtime)
VALUES
  ('experiment_queue.dispatch', 'experiment_queue', '实验异步提交队列调度',
   'experiment_queue.dispatch', 'interval', '30',
   JSON_OBJECT('ais_project_id', '100476', 'max_submissions', 20, 'stale_timeout_seconds', 600),
   1, 1800, UNIX_TIMESTAMP(), 'system', UNIX_TIMESTAMP(), UNIX_TIMESTAMP());
```

### 5.2 stale dispatching 失败兜底

`DISPATCHING=-2` 表示调度器已经预留 quota，但还没有完成 AIS submit 和本地 run 回写。调度第 0 步先处理超时 dispatching。

超时后的 AIS 状态是未知的：可能尚未调用 AIS，也可能 AIS run 已经创建但本地还没写回。为了避免重复提交，stale dispatching **不能回滚到 QUEUED 重试**，应标记为 `FAILED`，释放本地 `gpu_allocation_detail`，并在 metadata 中记录 `dispatch_timeout_state_unknown=true`，由人工排查 AIS 侧状态。

查询超时 dispatching：

```sql
SELECT id
FROM compass_experiment_runs
WHERE experiment_run_status = -2
  AND updated_at < NOW() - INTERVAL :stale_timeout_seconds SECOND;
```

恢复动作：

```sql
UPDATE compass_experiment_runs
SET experiment_run_status = -1,
    gpu_allocation_detail = NULL,
    experiment_run_metadata = :metadata_with_last_dispatch_timeout
WHERE id = :run_id
  AND experiment_run_status = -2;
```

超时失败兜底必须和正常 dispatch 在同一个 scheduled task 内完成，不要单独建一个 stale recovery 定时任务，避免并发处理正在提交 AIS 的 run。

### 5.3 team dedicated 阶段

策略来自需求：

1. 获取所有 active team 以及每个 team 的 dedicated quota。
2. 逐个 team 遍历。
3. 查询该 team active runs。
4. 从 active runs 中提取 dedicated 已占用量。
5. 查询该 team queued runs。
6. 按 `priority DESC, queued_at ASC, id ASC` 遍历队列。
7. dedicated 足够则只用 dedicated 提交；不足则结束当前 team 遍历。

伪代码：

```python
for team in teams:
    dedicated_total = dedicated_quota_by_team.get(team.id, 0)
    active_runs = run_repo.list_active_runs(ais_project_id, team_id=team.id)
    dedicated_used = sum_alloc(active_runs, quota_type="dedicated")
    dedicated_available_by_team[team.id] = max(0, dedicated_total - dedicated_used)

    queued_runs = run_repo.list_queued_runs(
        ais_project_id=ais_project_id,
        team_id=team.id,
    )

    for run in queued_runs:
        required = gpu_required(run)
        if dedicated_available_by_team[team.id] < required:
            break

        allocation = dedicated_allocation(team, required)
        result = reserve_and_submit(run, allocation)
        if result == "submitted":
            dedicated_available_by_team[team.id] -= required
            continue
        if result == "reserve_missed":
            continue
        if result == "submit_failed":
            break
```

注意：dedicated 阶段一定不能使用 shared quota。

### 5.4 global shared 阶段

需求策略：

1. 遍历完所有 team 后，获取所有 active runs。
2. 提取 shared quota 已占用量和余量。
3. 获取所有 queued runs。
4. 遍历全局 queued runs。
5. 当前 run 所在 team 的 dedicated 余量 + shared 余量 = 当前可用。
6. 够用则使用混合 quota 提交。
7. 不够用则退出全局遍历。

伪代码：

```python
active_runs = run_repo.list_active_runs(ais_project_id)
shared_total = resource_repo.get_shared_quota(ais_project_id)
shared_used = sum_alloc(active_runs, quota_type="shared")
shared_available = max(0, shared_total - shared_used)

queued_runs = run_repo.list_queued_runs(ais_project_id)

for run in queued_runs:
    required = gpu_required(run)
    team_dedicated_available = dedicated_available_by_team.get(run.team_id, 0)
    total_available = team_dedicated_available + shared_available

    if total_available < required:
        break

    dedicated_part = min(team_dedicated_available, required)
    shared_part = required - dedicated_part
    allocation = []
    if dedicated_part > 0:
        allocation.append(make_dedicated_alloc(run.team_id, dedicated_part))
    if shared_part > 0:
        allocation.append(make_shared_alloc(shared_part))

    result = reserve_and_submit(run, allocation)
    if result == "submitted":
        dedicated_available_by_team[run.team_id] = team_dedicated_available - dedicated_part
        shared_available -= shared_part
        continue
    if result == "reserve_missed":
        continue
    if result == "submit_failed":
        break
```

shared 阶段如果队头资源不足，直接退出，不跳过队头找更小的实验，保证全局 priority/FIFO 语义。

### 5.5 reserve and submit 原子步骤

先 CAS 预留 quota：

```sql
UPDATE compass_experiment_runs
SET experiment_run_status = -2,
    gpu_allocation_detail = :allocation_json,
    experiment_run_metadata = :metadata_with_dispatch_started,
    updated_at = CURRENT_TIMESTAMP
WHERE id = :run_id
  AND experiment_run_status = -1;
```

`affected_rows=1` 才能继续 AIS submit。否则表示 run 已被取消、已被人工处理，或被另一轮任务处理。

AIS submit 成功后更新原 run：

```sql
UPDATE compass_experiment_runs
SET ais_experiment_run_id = :ais_run_id,
    experiment_run_status = 0,
    training_config_list = :rewritten_training_config_json,
    experiment_run_metadata = :metadata_with_ais_run_cmd,
    updated_at = CURRENT_TIMESTAMP
WHERE id = :run_id
  AND experiment_run_status = -2;
```

AIS submit 或 rewrite 失败时：

```sql
UPDATE compass_experiment_runs
SET experiment_run_status = -1,
    gpu_allocation_detail = NULL,
    experiment_run_metadata = :metadata_with_last_dispatch_error,
    updated_at = CURRENT_TIMESTAMP
WHERE id = :run_id
  AND experiment_run_status = -2;
```

失败处理建议：

- transient 错误：保留 queued 状态，记录 `metadata.resource_queue.last_dispatch_error` 和 `dispatch_attempts`。
- AIS run 已创建但后续 config rewrite / `mark_dispatch_success` 失败：不要回滚为 queued，避免下一轮重复创建 AIS run；记录 `dispatch_created_ais_run_id`，并将本地 run 标记为 failed，后续人工处理 AIS 侧 run。
- permanent 错误：将 `experiment_run_status` 改为 `3`，保留 `priority/queued_at` 作为历史记录，避免无限重试。
- 同一个 run 失败时本轮停止当前 team 或全局队列，避免后续实验绕过队头。

## 6. 数据库与 ORM 改动

### 6.1 `compass_experiment_runs`

生产库已新增字段，但代码层仍需同步 SQLModel 和 migration 脚本，保证本地/测试/新环境可建表。

建议补充 migration：

```sql
ALTER TABLE compass_experiment_runs
  MODIFY COLUMN experiment_run_status INT NOT NULL DEFAULT 0
    COMMENT 'Experiment run status: -2=dispatching, -1=queued, 0=waiting, 1=running, 2=completed, 3=failed, 4=stopped',
  ADD COLUMN gpu_allocation_detail TEXT COLLATE utf8mb4_general_ci COMMENT 'GPU 分配明细 JSON: [{"quota_id":1,"quota_type":"dedicated","team_name":"SFT","gpu_count":8}]',
  ADD COLUMN priority INT NOT NULL DEFAULT 0 COMMENT '排队优先级 1-10, higher=more urgent, 0=未设置/历史兼容',
  ADD COLUMN queued_at TIMESTAMP NULL DEFAULT NULL COMMENT '入队时间（作为历史记录保留）',
  ADD COLUMN team_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'team id';

ALTER TABLE compass_experiment_runs
  ADD KEY idx_queue_dispatch (experiment_run_status, priority, queued_at),
  ADD KEY idx_resource_team_active (ais_project_id, team_id, experiment_run_status);
```

如果生产表已经加过字段，migration 要写成幂等补丁或由 DBA 手工确认后执行。

### 6.2 `ExperimentRunStatus` 枚举

`app/infra/db/models/experiment_run.py` 和 `app/schemas/experiment.py` 都需要扩展状态枚举：

```python
class ExperimentRunStatus(IntEnum):
    DISPATCHING = -2
    QUEUED = -1
    WAITING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    STOPPED = 4
```

对外序列化时，实验列表和详情接口把 `QUEUED`、`DISPATCHING` 映射为 `WAITING`。队列管理接口返回真实内部状态。

### 6.3 `ExperimentRun` ORM

`app/infra/db/models/experiment_run.py` 需要新增：

```python
gpu_allocation_detail: Optional[str] = Field(
    default=None,
    sa_column=Column("gpu_allocation_detail", TEXT(collation="utf8mb4_general_ci"), nullable=True),
)
priority: int = Field(
    default=0,
    sa_column=Column(Integer, nullable=False, server_default=text("0")),
)
queued_at: Optional[datetime] = Field(
    default=None,
    sa_column=Column(TIMESTAMP, nullable=True),
)
team_id: int = Field(
    default=0,
    sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
)
```

`__table_args__` 增加：

```python
Index("idx_queue_dispatch", "experiment_run_status", "priority", "queued_at"),
Index("idx_resource_team_active", "ais_project_id", "team_id", "experiment_run_status"),
```

### 6.4 Repository 方法

`ExperimentRunRepository` 增加：

| 方法 | 说明 |
|---|---|
| `list_queued_runs(ais_project_id, team_id=None, limit=None)` | 查询 queued runs，按 priority/FIFO 排序 |
| `list_dispatching_runs(ais_project_id, stale_before=None)` | 查询 dispatching / stale dispatching |
| `list_active_resource_runs(ais_project_id, team_id=None)` | 查询非终态 runs，用于计算 usage |
| `reserve_queued_run(run_id, allocation_json, metadata)` | queued -> dispatching，按状态保护并预留资源 |
| `mark_dispatch_success(run_id, ais_run_id, training_config_json, metadata)` | AIS submit 成功后更新原 run |
| `rollback_dispatch(run_id, metadata)` | AIS 创建前提交失败后回滚 allocation 并回到 queued |
| `mark_dispatch_failed(run_id, metadata)` | AIS 状态未知或 AIS 已创建但本地写回失败时标记 failed，释放本地 allocation |
| `cancel_queued_run(run_id)` | 仅 queued 状态可取消，置 STOPPED |
| `update_queue_priority(run_id, priority)` | 仅 queued 状态可更新 priority |

查询 queued runs 的条件：

```sql
experiment_run_status = -1
```

查询 occupying runs 的条件：

```sql
experiment_run_status IN (-2, 0, 1)
AND gpu_allocation_detail IS NOT NULL
```

## 7. 接口改动

### 7.1 旧提交接口

接口路径不变：

```text
POST /api/v1/experiments/{ais_experiment_id}/runs
```

Request 新增可选字段：

```python
priority: Optional[int] = Field(default=5, ge=1, le=10)
```

Response 新增可选字段：

```python
queue_id: Optional[int] = None
run_id: Optional[int] = None
```

兼容规则：

- 老调用方不传 priority，默认 5。
- 入队成功时 DB 写入 `experiment_run_status=-1`，响应仍返回 `status=0`、`ais_run_id=""`，兼容旧前端。
- 前端如果需要跳转详情页，使用 `run_id` / `queue_id`。
- AIS 真实 run id 会在调度成功后写回 `ais_experiment_run_id`。

### 7.2 队列管理接口

建议新增 router：

```text
app/routers/api/experiment_queue.py
prefix: /api/v1/experiment-queue
```

| Method | Path | 功能 |
|---|---|---|
| GET | `/summary` | 资源池概览：dedicated/shared quota、used、available、queued count |
| GET | `/runs` | 排队列表，支持 `team_id`、`ais_project_id` |
| PATCH | `/runs/{run_id}/priority` | 调整排队优先级 |
| POST | `/runs/{run_id}/cancel` | 取消 queued run |
| POST | `/dispatch-now` | 手工触发一次 dispatch，限 BE/admin |

队列管理 API 应挂在需要登录的 router 下，尤其是 `dispatch-now`、`cancel`、`priority` 这类会改变调度状态的接口。

队列列表返回字段：

```python
class ExperimentQueueRunItem(BaseModel):
    run_id: int
    ais_project_id: str
    ais_experiment_id: str
    ais_experiment_run_id: str
    run_name: str
    creator: str
    team_id: int
    team_name: Optional[str]
    gpu_required: int
    priority: int
    queued_at: datetime
    position: int
    queue_state: Literal["queued", "dispatching"]
    last_dispatch_error: Optional[str] = None
```

### 7.3 实验列表/详情接口

实验列表和详情需要把内部状态映射为旧状态。建议补充两个展示字段：

- `queue_state`: `queued` / `dispatching` / `submitted` / `None`
- `queued_at`: 用于展示排队时间

若前端暂不改造，服务端应把 `-1/-2` 映射为 `0` 返回，排队 run 会显示为 waiting 且无 AIS link。

## 8. 文件改造清单

### 8.1 新增文件

| 文件 | 说明 |
|---|---|
| `app/services/experiments/experiment_queue_service.py` | 队列查询、取消、改优先级 |
| `app/services/experiments/experiment_resource_allocation_service.py` | dedicated/shared quota 计算和 allocation 生成 |
| `app/services/experiments/experiment_queue_dispatch_task.py` | 定时调度任务入口 |
| `app/schemas/experiment_queue.py` | 队列管理 API schema |
| `app/routers/api/experiment_queue.py` | 队列管理 API |
| `scripts/migration/patch_compass_experiment_runs_queue_fields.sql` | run 表队列字段补丁，生产已存在时可跳过 |

### 8.2 修改文件

| 文件 | 改动 |
|---|---|
| `app/infra/db/models/experiment_run.py` | 加 `QUEUED/DISPATCHING` 状态和 `gpu_allocation_detail`、`priority`、`queued_at`、`team_id` |
| `app/repositories/experiment_run_repository.py` | 加队列和 CAS 方法 |
| `app/services/experiments/experiment_run_service.py` | 拆分同步 create，新增 queued create 和 dispatch queued |
| `app/schemas/experiment.py` | 状态枚举加 `QUEUED/DISPATCHING`，create request/response 加 priority、queue_id/run_id |
| `app/routers/api/experiments.py` | 旧接口逻辑保持，返回语义改为入队成功 |
| `app/services/task_scheduler.py` | import 新 dispatch task 模块 |
| `app/routers/api/__init__.py` | 注册 `experiment_queue` router |

## 9. 调度算法细节

### 9.1 active / queued / occupying 口径

| 名称 | 口径 |
|---|---|
| active runs | `experiment_run_status NOT IN (2,3,4)` |
| queued runs | `experiment_run_status=-1` |
| dispatching runs | `experiment_run_status=-2` |
| occupying runs | `experiment_run_status IN (-2,0,1) AND gpu_allocation_detail IS NOT NULL` |
| final runs | `status IN (2,3,4)` |

### 9.2 dedicated 阶段为什么按 team break

同一个 team 内，队头实验 dedicated 不够时直接停止该 team，本轮不看后面的更小实验。这样可避免小实验绕过大实验，队列语义清晰。

### 9.3 shared 阶段为什么全局 break

shared 是所有 team 的公共池。全局队头实验资源不够时停止全局遍历，避免低优先级或较晚入队的实验抢先消费 shared。

### 9.4 混合 quota 分配顺序

shared 阶段对单个 run：

1. 优先使用该 run 所属 team 的 dedicated 余量。
2. dedicated 不足部分使用 shared。
3. 如果 dedicated 余量为 0，则纯 shared。
4. 如果 dedicated + shared 仍不够，则停止全局调度。

## 10. 状态更新与资源释放

AIS callback 仍走旧接口：

```text
POST /api/v1/experiments/{ais_experiment_id}/runs/{ais_experiment_run_id}
```

现有 `update_experiment_run()` 主流程不需要显式释放 quota。只要 run 进入终态，usage 查询排除 `experiment_run_status IN (2,3,4)`，资源自然释放。

建议补充：

- 终态更新时保留 `gpu_allocation_detail` 用于审计。
- `STOPPED=4` 当前代码已存在，也应视为终态。
- 排队取消时直接置 `STOPPED=4`，清空 `gpu_allocation_detail`；保留 `priority/queued_at` 作为排队历史记录。
- `DISPATCHING` 正在提交 AIS，用户 stop 应拒绝或等待调度完成后重试，避免本地 STOPPED 但 AIS run 已创建却未写回。

## 11. 测试方案

### 11.1 单元测试

新增测试文件建议：

| 文件 | 覆盖点 |
|---|---|
| `tests/services/test_experiment_queue_service.py` | queued 查询、priority 排序、取消、stale failed |
| `tests/services/test_experiment_resource_allocation_service.py` | dedicated/shared usage 统计、混合分配 |
| `tests/services/test_experiment_queue_dispatch_task.py` | 两阶段调度、break 语义、CAS miss、submit failure |
| `tests/services/test_experiment_run_async_create.py` | 旧 create 入队、metadata/snapshot/config template 保留 |

### 11.2 关键用例

1. 用户提交实验，不调用 AIS，run 表产生 queued row。
2. team dedicated 足够，只写 dedicated allocation，并调用 AIS。
3. team dedicated 不足时，该 team 队列停止，不能使用 shared。
4. shared 阶段 dedicated + shared 足够，写混合 allocation。
5. shared 阶段队头不足，后续小实验不能越过队头。
6. AIS submit 成功后，原 run 写回 `ais_experiment_run_id`，保留 `priority/queued_at` 作为排队历史记录。
7. AIS submit 失败后，清空 allocation，保留 queued 状态并记录错误。
8. AIS submit 成功但本地 DB 写回失败后，不回滚 queued，不重复提交 AIS，并记录已创建的 AIS run id。
9. dispatching 超时后，stale recovery 标记本地 failed，清空 allocation，不回到 queued，避免重复提交。
10. 终态 run 不计入 usage。
11. 取消 queued run 后不能再被调度。

## 12. 风险与处理

| 风险 | 处理 |
|---|---|
| AIS submit 成功但 DB 更新失败 | 不回滚 queued；记录 `dispatch_created_ais_run_id`，并将本地 run 标记 failed，后续人工处理 AIS 侧 run |
| 历史 `status=0` 且 `ais_experiment_run_id=''` 脏数据 | 不参与队列查询；queued 只认 `experiment_run_status=-1` |
| 多实例重复调度 | scheduled task 锁 + run 级 CAS 双保险 |
| shared quota 配置多条 | 短期 sum 聚合，长期约束每 project 一条 shared quota |
| 用户没有 team_id | 提交阶段返回 400；不进入队列 |
| GPU 需求无法解析 | 提交阶段返回 422；不进入队列 |
| 无限重试失败 run | metadata 记录 `dispatch_attempts`，超过阈值改 FAILED |

## 13. 分阶段落地

1. 补齐 ORM / repository / schema，旧接口改为只入队。
2. 实现 dispatch task，但先在测试环境手动触发 `/dispatch-now` 验证。
3. 启用 interval scheduled task，设置较小 `max_submissions`。
4. 增加队列管理 API 和前端队列页。
5. 补 AIS 对账任务，用于修复 AIS 成功但 DB 未写回、外部手工提交等异常。
