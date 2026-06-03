#!/usr/bin/env python3
"""
分布式协调模块 — RankCoordinator + file-based barriers

集中管理：
  - 每个 step 哪些 rank 参与
  - 是否需要 barrier 通知 / 等待
  - barrier 标记文件的读写
"""

import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline_steps import Log


# =============================================================================
# Step 参与策略
# =============================================================================

class StepParticipation(Enum):
    """每个 step 的 rank 参与方式"""
    RANK_0_ONLY = "rank_0_only"
    ALL_RANKS = "all_ranks"
    RANK_0_IF_SINGLE_MP = "rank_0_if_single_mp"  # mp_size=1 → rank 0 only; mp_size>1 → all


STEP_POLICY: dict[str, StepParticipation] = {
    "preparation":      StepParticipation.RANK_0_ONLY,
    "step_1_download":  StepParticipation.RANK_0_ONLY,
    "step_2_convert":   StepParticipation.RANK_0_IF_SINGLE_MP,
    "step_3_train":     StepParticipation.ALL_RANKS,
    "step_4_export":    StepParticipation.RANK_0_IF_SINGLE_MP,
    "step_5_upload":    StepParticipation.RANK_0_ONLY,
    "step_6_cleanup":   StepParticipation.RANK_0_ONLY,
    "post_process":     StepParticipation.RANK_0_ONLY,
}

# CPT pipeline step policy
STEP_POLICY_CPT: dict[str, StepParticipation] = {
    "preparation":        StepParticipation.RANK_0_ONLY,
    "step_1_download":    StepParticipation.RANK_0_ONLY,
    "step_2_preprocess":  StepParticipation.RANK_0_ONLY,
    "step_3_convert":     StepParticipation.RANK_0_IF_SINGLE_MP,
    "step_4_train":       StepParticipation.ALL_RANKS,
    "step_5_export":      StepParticipation.RANK_0_IF_SINGLE_MP,
    "step_6_upload":      StepParticipation.RANK_0_ONLY,
}


# =============================================================================
# RankCoordinator
# =============================================================================

class RankCoordinator:
    """集中管理 rank 分流逻辑，新增 step 只需在 STEP_POLICY 加一行。"""

    def __init__(self, rank: int, mp_size: int, shared_dir: Path,
                 policy: dict[str, StepParticipation] | None = None):
        self.rank = rank
        self.mp_size = mp_size
        self.shared_dir = shared_dir
        self._policy = policy or STEP_POLICY

    @property
    def is_rank_0(self) -> bool:
        return self.rank == 0

    def should_execute(self, step_name: str) -> bool:
        """当前 rank 是否应该执行此步骤"""
        policy = self._policy[step_name]
        if policy == StepParticipation.ALL_RANKS:
            return True
        if policy == StepParticipation.RANK_0_ONLY:
            return self.is_rank_0
        if policy == StepParticipation.RANK_0_IF_SINGLE_MP:
            return self.mp_size > 1 or self.is_rank_0
        return False

    def needs_barrier_after(self, step_name: str) -> bool:
        """执行完此步骤后，rank 0 是否需要发 barrier 信号"""
        policy = self._policy[step_name]
        return (
            policy == StepParticipation.RANK_0_IF_SINGLE_MP
            and self.mp_size == 1
            and self.is_rank_0
        )

    def needs_barrier_wait(self, step_name: str) -> bool:
        """当前 rank 是否需要等待 barrier（非执行者 + RANK_0_IF_SINGLE_MP）"""
        policy = self._policy[step_name]
        return (
            policy == StepParticipation.RANK_0_IF_SINGLE_MP
            and self.mp_size == 1
            and not self.is_rank_0
        )


# =============================================================================
# File-based barrier
# =============================================================================

def _barrier_file(step: int, shared_dir: Path) -> Path:
    return shared_dir / f".compass_tuning_step_{step}_done"


def barrier_signal(step: int, shared_dir: Path, log: "Log"):
    """Rank 0 完成某 step 后写入标记文件。"""
    marker = _barrier_file(step, shared_dir)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"done at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log.info(f"Barrier signal: step {step} done -> {marker}")


def barrier_wait(step: int, shared_dir: Path, log: "Log",
                 timeout: int = 7200, interval: int = 10):
    """Worker 节点轮询等待 rank 0 完成指定 step。

    默认超时 7200s (2h)，因为 step_1_download 下载大模型可能需要 30+ 分钟。
    """
    marker = _barrier_file(step, shared_dir)
    log.info(f"Rank: waiting for step {step} barrier ({marker}) ...")
    elapsed = 0
    while not marker.exists():
        if elapsed >= timeout:
            log.error(f"Barrier timeout ({timeout}s) waiting for step {step}")
            raise TimeoutError(f"Barrier timeout waiting for step {step}")
        time.sleep(interval)
        elapsed += interval
    log.info(f"Step {step} barrier cleared (waited {elapsed}s)")
