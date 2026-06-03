"""白名单：数据集 bin 预处理可选的 tokenizer 预设（页面对应选项）。

实际加载 tokenizer 时使用 ``tokenizer_spec``（与 ``sft_stats_service.build_tokenizer`` 的 ``hf:`` 前缀一致）。
HF 仓库 id 可按内网镜像策略替换；此处为公开默认可解析 id。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PreprocessTokenizerPreset:
    id: str
    label: str
    tokenizer_spec: str
    description: str = ""
    l1_config_path: str | None = None
    default_seq_length: int | None = None


_PRESETS: tuple[PreprocessTokenizerPreset, ...] = (
    PreprocessTokenizerPreset(
        id="qwen3",
        label="Qwen3",
        tokenizer_spec="hf:Qwen/Qwen3-0.6B",
        description="Uses the tokenizer for Qwen3 models.",
        l1_config_path="scripts/qwen3/config/qwen3_600m_finetune_full_sft.yaml",
        default_seq_length=32768,
    ),
    PreprocessTokenizerPreset(
        id="qwen3_5",
        label="Qwen2.5 tokenizer",
        tokenizer_spec="hf:Qwen/Qwen2.5-7B-Instruct",
        description="Uses the  tokenizer for Qwen2.5 models.",
        l1_config_path=None,
    ),
)

_PRESET_BY_ID: Dict[str, PreprocessTokenizerPreset] = {p.id: p for p in _PRESETS}


def list_preprocess_tokenizer_presets() -> List[PreprocessTokenizerPreset]:
    return list(_PRESETS)


def get_preprocess_tokenizer_preset(preset_id: str) -> PreprocessTokenizerPreset | None:
    if not preset_id or not str(preset_id).strip():
        return None
    return _PRESET_BY_ID.get(str(preset_id).strip())
