"""数据集 Web / Bearer 鉴权中的权限角色（完整 vs 算法受限）。"""

DATASET_ROLE_FULL = "full"
DATASET_ROLE_ALGORITHM = "algorithm"


def normalize_dataset_role(role: str | None) -> str:
    """将 token 中的角色归一为 full 或 algorithm。"""
    r = (role or DATASET_ROLE_FULL).strip().lower()
    if r == DATASET_ROLE_ALGORITHM:
        return DATASET_ROLE_ALGORITHM
    if r == DATASET_ROLE_FULL:
        return DATASET_ROLE_FULL
    return DATASET_ROLE_FULL


def is_algorithm_dataset_role(role: str | None) -> bool:
    return normalize_dataset_role(role) == DATASET_ROLE_ALGORITHM
