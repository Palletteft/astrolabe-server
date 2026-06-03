"""
LLaMA Factory 训练 YAML 预检（权威实现）。
`collect_llama_factory_preflight` 供 HTTP 返回结构化 issues，`run_training_preflight` 供 CLI/脚本（遇 error 则抛 ValueError）。
"""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

# SFT 必填（缺键、null、纯空白均视为空）
_REQUIRED_YAML_KEYS = (
    "model_name_or_path",
    "dataset",
    "stage",
    "finetuning_type",
    "output_dir",
    "learning_rate",
    "cutoff_len",
    "template",
    "report_to",
)


def _missing(key: str, yaml_cfg: dict[str, Any]) -> bool:
    return key not in yaml_cfg or yaml_cfg[key] is None


def _blank_str(val: Any) -> bool:
    return isinstance(val, str) and not val.strip()


def _parse_strict_int(raw: Any, field: str) -> tuple[int | None, str | None]:
    """
    必须为整数：拒绝 bool、非整数值的 float（如 1.5）、无法解析为整数的字符串。
    整数值的 float（如 1.0）视为合法。
    返回 (value, None) 成功；(None, error_message) 失败。
    """
    if isinstance(raw, bool):
        return None, f"{field} 必须为整数，当前为 {raw!r}"
    if isinstance(raw, int):
        return raw, None
    if isinstance(raw, float):
        if not raw.is_integer():
            return None, f"{field} 必须为整数，当前为 {raw!r}"
        return int(raw), None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None, f"{field} 必须为整数，当前为 {raw!r}"
        try:
            if "." in s or "e" in s.lower():
                fv = float(s)
                if not fv.is_integer():
                    return None, f"{field} 必须为整数，当前为 {raw!r}"
                return int(fv), None
            return int(s), None
        except (TypeError, ValueError):
            return None, f"{field} 必须为整数，当前为 {raw!r}"
    return None, f"{field} 必须为整数，当前为 {raw!r}"


def _first_missing_required_field(yaml_cfg: dict[str, Any]) -> str | None:
    for key in _REQUIRED_YAML_KEYS:
        if key not in yaml_cfg:
            return key
        val = yaml_cfg[key]
        if val is None:
            return key
        if _blank_str(val):
            return key
    return None


def validate_required_yaml_keys(yaml_cfg: dict[str, Any]) -> None:
    """LLaMA Factory 训练侧要求显式配置的键：缺键、null 或纯空白字符串则报错。"""
    missing_or_empty: list[str] = []
    for key in _REQUIRED_YAML_KEYS:
        if key not in yaml_cfg:
            missing_or_empty.append(f"{key}(缺键)")
            continue
        val = yaml_cfg[key]
        if val is None:
            missing_or_empty.append(f"{key}(null)")
            continue
        if _blank_str(val):
            missing_or_empty.append(f"{key}(空字符串)")
    if missing_or_empty:
        raise ValueError(
            "训练 YAML 缺少必填项或值为空，必须显式配置。"
            + f"。问题：{', '.join(missing_or_empty)}"
        )


def validate_report_to_none_only(yaml_cfg: dict[str, Any]) -> None:
    """本环境仅允许 report_to=none（缺键/空值由必填项校验处理，此处不重复报错）。

    非 none 时在预检中记为 **warning**，不阻止提交。
    """
    if "report_to" not in yaml_cfg:
        return
    raw = yaml_cfg["report_to"]
    if raw is None:
        return
    if _blank_str(raw):
        return
    s = str(raw).strip().lower()
    if s != "none":
        raise ValueError(f"本环境仅允许 report_to=none，当前为 {raw!r}")


def _deepspeed_is_active(yaml_cfg: dict[str, Any]) -> bool:
    ds = yaml_cfg.get("deepspeed")
    if ds is None or ds is False:
        return False
    if isinstance(ds, str) and ds.strip().lower() in ("none", "null", ""):
        return False
    return True


def _use_reentrant_is_strictly_true(yaml_cfg: dict[str, Any]) -> bool:
    gck = yaml_cfg.get("gradient_checkpointing_kwargs")
    if not isinstance(gck, dict):
        return False
    ur = gck.get("use_reentrant")
    if ur is True:
        return True
    if ur == 1:
        return True
    if isinstance(ur, str) and ur.strip().lower() == "true":
        return True
    return False


def validate_lora_deepspeed_use_reentrant(yaml_cfg: dict[str, Any]) -> None:
    """LoRA +有效 deepspeed 时 gradient_checkpointing_kwargs.use_reentrant 须为 true（与校验文档一致）。"""
    ft = yaml_cfg.get("finetuning_type")
    if ft is None or str(ft).strip().lower() != "lora":
        return
    if not _deepspeed_is_active(yaml_cfg):
        return
    if _use_reentrant_is_strictly_true(yaml_cfg):
        return
    gck = yaml_cfg.get("gradient_checkpointing_kwargs")
    ur = gck.get("use_reentrant") if isinstance(gck, dict) else None
    raise ValueError(
        "finetuning_type 为 lora 且启用 deepspeed 时，gradient_checkpointing_kwargs.use_reentrant 必须为 true，"
        f"当前为 {ur!r}"
    )


def validate_warmup_steps_product(yaml_cfg: dict[str, Any]) -> None:
    """max_steps×warmup_ratio 须为正整数且 ≥ 1（max_steps=-1 时不检查）。"""
    if _missing("max_steps", yaml_cfg) or _missing("warmup_ratio", yaml_cfg):
        return
    try:
        ms = int(yaml_cfg["max_steps"])
    except (TypeError, ValueError):
        return
    if ms == -1:
        return
    try:
        wr = float(yaml_cfg["warmup_ratio"])
    except (TypeError, ValueError):
        return
    if ms < 1 or wr < 0 or wr >= 1:
        return
    prod = ms * wr
    if abs(prod - round(prod)) > 1e-5 or prod < 1:
        raise ValueError(
            f"max_steps×warmup_ratio 须为正整数且 ≥ 1，当前约为 {prod}"
        )


def validate_cutoff_len_integer_and_positive(yaml_cfg: dict[str, Any]) -> None:
    """cutoff_len：须为整数且 >= 1（缺键由必填项校验处理）。"""
    if _missing("cutoff_len", yaml_cfg):
        return
    cl = yaml_cfg["cutoff_len"]
    clv, err = _parse_strict_int(cl, "cutoff_len")
    if err is not None:
        raise ValueError(err)
    if clv is None:
        raise ValueError("cutoff_len 必须为整数")
    if clv < 1:
        raise ValueError(f"cutoff_len 必须 >= 1，当前为 {clv}")


def _append_cutoff_len_power_of_two_warning(
    yaml_cfg: dict[str, Any], warnings: list[dict[str, Any]]
) -> None:
    """非 2 的整数幂时记为 warning，不阻止提交。"""
    if _missing("cutoff_len", yaml_cfg):
        return
    cl = yaml_cfg["cutoff_len"]
    try:
        clv = int(cl)
    except (TypeError, ValueError):
        return
    if clv < 1:
        return
    if clv & (clv - 1) != 0:
        warnings.append(
            {
                "severity": "warning",
                "message": (
                    "cutoff_len 必须为 2 的整数幂（如 512、1024、4096、8192），"
                    f"当前为 {clv}"
                ),
                "field": "cutoff_len",
            }
        )


def warn_training_numeric_args(yaml_cfg: dict[str, Any]) -> None:
    """训练相关数值：类型与合法范围；不合规仅 WARNING。"""
    if not _missing("per_device_train_batch_size", yaml_cfg):
        try:
            v = int(yaml_cfg["per_device_train_batch_size"])
            if v < 1:
                log.warning(
                    "[preflight] per_device_train_batch_size 应 >= 1，当前为 %s",
                    v,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] per_device_train_batch_size 应为整数，当前为 %r",
                yaml_cfg["per_device_train_batch_size"],
            )

    if not _missing("gradient_accumulation_steps", yaml_cfg):
        try:
            v = int(yaml_cfg["gradient_accumulation_steps"])
            if v < 1:
                log.warning(
                    "[preflight] gradient_accumulation_steps 应 >= 1，当前为 %s",
                    v,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] gradient_accumulation_steps 应为整数，当前为 %r",
                yaml_cfg["gradient_accumulation_steps"],
            )

    if not _missing("learning_rate", yaml_cfg):
        try:
            lr = float(yaml_cfg["learning_rate"])
            if lr <= 0 or lr > 1.0:
                log.warning(
                    "[preflight] learning_rate 建议在 (0, 1] 内，当前为 %s",
                    lr,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] learning_rate 应为浮点数，当前为 %r",
                yaml_cfg["learning_rate"],
            )

    if not _missing("max_steps", yaml_cfg):
        try:
            v = int(yaml_cfg["max_steps"])
            if v < 1:
                log.warning("[preflight] max_steps 应 >= 1，当前为 %s", v)
        except (TypeError, ValueError):
            log.warning(
                "[preflight] max_steps 应为整数，当前为 %r",
                yaml_cfg["max_steps"],
            )

    if not _missing("warmup_ratio", yaml_cfg):
        try:
            w = float(yaml_cfg["warmup_ratio"])
            if w < 0 or w >= 1:
                log.warning(
                    "[preflight] warmup_ratio 应在 [0, 1) 内，当前为 %s",
                    w,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] warmup_ratio 应为浮点数，当前为 %r",
                yaml_cfg["warmup_ratio"],
            )

    if not _missing("ddp_timeout", yaml_cfg):
        try:
            v = int(yaml_cfg["ddp_timeout"])
            if v < 1:
                log.warning(
                    "[preflight] ddp_timeout（秒）应 >= 1，当前为 %s",
                    v,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] ddp_timeout 应为整数，当前为 %r",
                yaml_cfg["ddp_timeout"],
            )

    if not _missing("preprocessing_num_workers", yaml_cfg):
        try:
            v = int(yaml_cfg["preprocessing_num_workers"])
            if v < 0:
                log.warning(
                    "[preflight] preprocessing_num_workers 应 >= 0，当前为 %s",
                    v,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] preprocessing_num_workers 应为整数，当前为 %r",
                yaml_cfg["preprocessing_num_workers"],
            )

    if not _missing("dataloader_num_workers", yaml_cfg):
        try:
            v = int(yaml_cfg["dataloader_num_workers"])
            if v < 0:
                log.warning(
                    "[preflight] dataloader_num_workers 应 >= 0，当前为 %s",
                    v,
                )
        except (TypeError, ValueError):
            log.warning(
                "[preflight] dataloader_num_workers 应为整数，当前为 %r",
                yaml_cfg["dataloader_num_workers"],
            )

    if not _missing("logging_steps", yaml_cfg):
        try:
            v = int(yaml_cfg["logging_steps"])
            if v < 1:
                log.warning("[preflight] logging_steps 应 >= 1，当前为 %s", v)
        except (TypeError, ValueError):
            log.warning(
                "[preflight] logging_steps 应为整数，当前为 %r",
                yaml_cfg["logging_steps"],
            )


def info_training_suggestions(yaml_cfg: dict[str, Any]) -> None:
    """仅打 info 日志，不中断。"""
    if not _missing("learning_rate", yaml_cfg):
        try:
            lr = float(yaml_cfg["learning_rate"])
            if 0 < lr <= 1.0 and (lr < 1e-7 or lr > 1e-3):
                log.info(
                    "[preflight] 经验上 learning_rate 常见在约 1e-7～1e-3 之间，当前为 %s（仍满足 (0,1] 规则时可继续）",
                    yaml_cfg["learning_rate"],
                )
        except (TypeError, ValueError):
            pass

    if _missing("max_steps", yaml_cfg) or _missing("warmup_ratio", yaml_cfg):
        return
    try:
        ms = int(yaml_cfg["max_steps"])
        wr = float(yaml_cfg["warmup_ratio"])
        if ms < 1 or wr < 0 or wr >= 1:
            return
        steps = ms * wr
        if not float(steps).is_integer() or steps < 1:
            log.info(
                "[preflight] 建议 max_steps×warmup_ratio（预热步数）为整数且 ≥ 1；当前约为 %s",
                steps,
            )
    except (TypeError, ValueError):
        pass


def _collect_numeric_blocking(yaml_cfg: dict[str, Any], errors: list[dict[str, Any]]) -> None:
    """类型与取值范围：不合规记为 error（与 SFT 提交拦截对齐）。"""
    if not _missing("per_device_train_batch_size", yaml_cfg):
        raw = yaml_cfg["per_device_train_batch_size"]
        v, err = _parse_strict_int(raw, "per_device_train_batch_size")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "per_device_train_batch_size",
                    "message": err,
                }
            )
        elif v is not None and v < 1:
            errors.append(
                {
                    "severity": "error",
                    "field": "per_device_train_batch_size",
                    "message": f"per_device_train_batch_size 须为 >0 的整数，当前为 {v}",
                }
            )

    if not _missing("gradient_accumulation_steps", yaml_cfg):
        raw = yaml_cfg["gradient_accumulation_steps"]
        v, err = _parse_strict_int(raw, "gradient_accumulation_steps")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "gradient_accumulation_steps",
                    "message": err,
                }
            )
        elif v is not None and v < 1:
            errors.append(
                {
                    "severity": "error",
                    "field": "gradient_accumulation_steps",
                    "message": f"gradient_accumulation_steps 须为 >0 的整数，当前为 {v}",
                }
            )

    if not _missing("learning_rate", yaml_cfg):
        raw = yaml_cfg["learning_rate"]
        try:
            lr = float(raw)
            if lr <= 0:
                errors.append(
                    {
                        "severity": "error",
                        "field": "learning_rate",
                        "message": f"learning_rate 须 > 0，当前为 {lr}",
                    }
                )
        except (TypeError, ValueError):
            errors.append(
                {
                    "severity": "error",
                    "field": "learning_rate",
                    "message": f"learning_rate 必须为数值，当前为 {raw!r}",
                }
            )

    if not _missing("max_steps", yaml_cfg):
        raw = yaml_cfg["max_steps"]
        v, err = _parse_strict_int(raw, "max_steps")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "max_steps",
                    "message": err,
                }
            )
        elif v is not None and v < -1:
            errors.append(
                {
                    "severity": "error",
                    "field": "max_steps",
                    "message": f"max_steps 须为整数且 >= -1，当前为 {v}",
                }
            )

    if not _missing("warmup_ratio", yaml_cfg):
        raw = yaml_cfg["warmup_ratio"]
        try:
            w = float(raw)
            if w < 0 or w >= 1:
                errors.append(
                    {
                        "severity": "error",
                        "field": "warmup_ratio",
                        "message": f"warmup_ratio 须在 [0, 1) 内，当前为 {w}",
                    }
                )
        except (TypeError, ValueError):
            errors.append(
                {
                    "severity": "error",
                    "field": "warmup_ratio",
                    "message": f"warmup_ratio 必须为浮点数，当前为 {raw!r}",
                }
            )

    if not _missing("ddp_timeout", yaml_cfg):
        raw = yaml_cfg["ddp_timeout"]
        v, err = _parse_strict_int(raw, "ddp_timeout")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "ddp_timeout",
                    "message": err,
                }
            )
        elif v is not None and v < 1:
            errors.append(
                {
                    "severity": "error",
                    "field": "ddp_timeout",
                    "message": f"ddp_timeout（秒）须为 >0 的整数，当前为 {v}",
                }
            )

    if not _missing("preprocessing_num_workers", yaml_cfg):
        raw = yaml_cfg["preprocessing_num_workers"]
        v, err = _parse_strict_int(raw, "preprocessing_num_workers")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "preprocessing_num_workers",
                    "message": err,
                }
            )
        elif v is not None and v < 0:
            errors.append(
                {
                    "severity": "error",
                    "field": "preprocessing_num_workers",
                    "message": f"preprocessing_num_workers 须为 >=0 的整数，当前为 {v}",
                }
            )

    if not _missing("dataloader_num_workers", yaml_cfg):
        raw = yaml_cfg["dataloader_num_workers"]
        v, err = _parse_strict_int(raw, "dataloader_num_workers")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "dataloader_num_workers",
                    "message": err,
                }
            )
        elif v is not None and v < 0:
            errors.append(
                {
                    "severity": "error",
                    "field": "dataloader_num_workers",
                    "message": f"dataloader_num_workers 须为 >=0 的整数，当前为 {v}",
                }
            )

    if not _missing("logging_steps", yaml_cfg):
        raw = yaml_cfg["logging_steps"]
        v, err = _parse_strict_int(raw, "logging_steps")
        if err is not None:
            errors.append(
                {
                    "severity": "error",
                    "field": "logging_steps",
                    "message": err,
                }
            )
        elif v is not None and v < 1:
            errors.append(
                {
                    "severity": "error",
                    "field": "logging_steps",
                    "message": f"logging_steps 须为 >0 的整数，当前为 {v}",
                }
            )


def _collect_infos(yaml_cfg: dict[str, Any], infos: list[dict[str, Any]]) -> None:
    if not _missing("learning_rate", yaml_cfg):
        try:
            lr = float(yaml_cfg["learning_rate"])
            if 0 < lr <= 1.0 and (lr < 1e-7 or lr > 1e-3):
                infos.append(
                    {
                        "severity": "info",
                        "field": "learning_rate",
                        "message": (
                            "经验上 learning_rate 常见在约 1e-7～1e-3 之间，当前为 "
                            f"{yaml_cfg['learning_rate']}（仍满足 (0,1] 规则时可继续）"
                        ),
                    }
                )
        except (TypeError, ValueError):
            pass

    # max_steps×warmup_ratio 的强校验见 validate_warmup_steps_product


def collect_llama_factory_preflight(
    yaml_cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """
    返回与前端 ValidationResult 对齐的结构：errors / warnings / infos。
    各 issue 含 severity、message、field（可选）。
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    infos: list[dict[str, Any]] = []

    try:
        validate_required_yaml_keys(yaml_cfg)
    except ValueError as e:
        errors.append(
            {
                "severity": "error",
                "message": str(e),
                "field": _first_missing_required_field(yaml_cfg),
            }
        )

    try:
        validate_report_to_none_only(yaml_cfg)
    except ValueError as e:
        warnings.append(
            {
                "severity": "warning",
                "message": str(e),
                "field": "report_to",
            }
        )

    try:
        validate_cutoff_len_integer_and_positive(yaml_cfg)
    except ValueError as e:
        errors.append(
            {
                "severity": "error",
                "message": str(e),
                "field": "cutoff_len",
            }
        )

    _append_cutoff_len_power_of_two_warning(yaml_cfg, warnings)

    _collect_numeric_blocking(yaml_cfg, errors)

    try:
        validate_lora_deepspeed_use_reentrant(yaml_cfg)
    except ValueError as e:
        errors.append(
            {
                "severity": "error",
                "message": str(e),
                "field": "gradient_checkpointing_kwargs.use_reentrant",
            }
        )

    try:
        validate_warmup_steps_product(yaml_cfg)
    except ValueError as e:
        errors.append(
            {
                "severity": "error",
                "message": str(e),
                "field": "warmup_ratio",
            }
        )

    _collect_infos(yaml_cfg, infos)

    return {"errors": errors, "warnings": warnings, "infos": infos}


def collect_llama_factory_preflight_from_yaml_text(
    content: str,
) -> dict[str, list[dict[str, Any]]]:
    """
    HTTP / 创建实验页专用：从表单序列化的 YAML 文本做完整预检（解析 + collect_llama_factory_preflight）。
    YAML 根非法时返回单条 error，不抛异常。
    """
    try:
        cfg = parse_training_config_yaml_to_dict(content)
    except ValueError as e:
        return {
            "errors": [
                {
                    "severity": "error",
                    "message": str(e),
                    "field": None,
                }
            ],
            "warnings": [],
            "infos": [],
        }
    return collect_llama_factory_preflight(cfg)


def run_training_preflight(yaml_cfg: dict[str, Any]) -> bool:
    """与 collect_llama_factory_preflight 一致；存在 blocking error 时抛 ValueError。"""
    result = collect_llama_factory_preflight(yaml_cfg)
    if result["errors"]:
        raise ValueError(result["errors"][0]["message"])
    for w in result["warnings"]:
        log.warning("%s", w.get("message", w))
    for info in result["infos"]:
        log.info("%s", info.get("message", info))
    return True


def parse_training_config_yaml_to_dict(content: str) -> dict[str, Any]:
    """解析前端组装的带 `###` 分段头的 YAML 为单层 dict（与 PyYAML 嵌套结构一致）。"""
    import yaml

    lines: list[str] = []
    for line in content.splitlines():
        if line.strip().startswith("###"):
            continue
        lines.append(line)
    text = "\n".join(lines)
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("训练配置 YAML 根节点必须为 mapping（字典）")
    return data
