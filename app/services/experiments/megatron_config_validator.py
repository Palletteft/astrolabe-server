"""Megatron training config validator

Implements validation rules per megatron_validation_rules_summary.md:
- 27 strict constraints (block creation): S02-S28, S29-S40
- 5 soft constraints (warn then allow): W01, W07-W10
- 5 informational tips: I03-I08
"""
import logging
from typing import Any, Optional

import yaml as yaml_mod

from app.schemas.experiment import ValidationIssue, ValidationResult

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_TYPES = {
    "qwen3_600m", "qwen3_1p7b", "qwen3_4b", "qwen3_8b",
    "qwen3_14b", "qwen3_32b", "qwen3_30b_a3b", "qwen3_235b_a22b",
    "compass_v4", "compass_v4_1p5b", "compass_v4_6b_a1b", "compass_max",
}


class MegatronConfigValidator:
    """Megatron training config validator — parses YAML and runs validation rules"""

    def validate(
        self,
        training_config_list: list,
        task_type: str,
        framework: str,
        instances: int | None = None,
        gpu_per_node: int | None = None,
    ) -> ValidationResult:
        """Validate training config, returns errors / warnings / infos"""
        normalized_framework = framework.replace("-debug", "")
        if normalized_framework != "megatron":
            return ValidationResult()

        cfg = self._parse_first_config(training_config_list)
        if cfg is None:
            return ValidationResult(
                errors=[ValidationIssue(
                    code="PARSE",
                    message="Failed to parse training config YAML",
                    severity="error",
                )]
            )

        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []
        infos: list[ValidationIssue] = []

        self._check_strict(cfg, task_type, errors, instances=instances, gpu_per_node=gpu_per_node)
        self._check_warnings(cfg, warnings)
        self._check_infos(cfg, infos)

        return ValidationResult(errors=errors, warnings=warnings, infos=infos)

    # ─── YAML parsing ─────────────────────────────────────────────────────

    @staticmethod
    def _parse_first_config(training_config_list: list) -> Optional[dict]:
        """Extract and parse file_content YAML from the first config entry"""
        if not training_config_list:
            return None

        first = training_config_list[0]
        file_content = (
            first.file_content
            if hasattr(first, "file_content")
            else first.get("file_content") if isinstance(first, dict) else None
        )
        if not file_content:
            return None

        try:
            parsed = yaml_mod.safe_load(file_content)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    # ─── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _get(cfg: dict, dotted_key: str) -> Any:
        """Read a nested value by dotted key, e.g. 'train.train_epochs'"""
        parts = dotted_key.split(".")
        cur: Any = cfg
        for p in parts:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(p)
        return cur

    @staticmethod
    def _is_empty(value: Any) -> bool:
        """Check if value is None, empty string, or the literal 'null' string"""
        if value is None:
            return True
        if isinstance(value, str) and value.strip().lower() in ("", "null"):
            return True
        return False

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _to_int(value: Any) -> Optional[int]:
        if value is None:
            return None
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _to_bool(value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lower = value.strip().lower()
            if lower == "true":
                return True
            if lower == "false":
                return False
        return None

    # ─── Strict constraints S01-S37 ────────────────────────────────────────

    def _check_strict(
        self,
        cfg: dict,
        task_type: str,
        errors: list[ValidationIssue],
        *,
        instances: int | None = None,
        gpu_per_node: int | None = None,
    ) -> None:

        # S29: train_iters / train_samples / train_epochs — at most one may be set (replaces S01)
        train_epochs = self._get(cfg, "train.train_epochs")
        train_iters = self._get(cfg, "train.train_iters")
        train_samples = self._get(cfg, "train.train_samples")
        set_count = sum(1 for v in [train_iters, train_samples, train_epochs] if not self._is_empty(v))
        if set_count > 1:
            errors.append(ValidationIssue(
                code="S29",
                message="train_iters, train_samples, and train_epochs are mutually exclusive — set exactly one",
                field="train.train_iters",
                severity="error",
            ))

        # S30: train_samples must be positive
        ts = self._to_int(train_samples)
        if ts is not None and ts <= 0:
            errors.append(ValidationIssue(
                code="S30",
                message="train_samples must be greater than 0",
                field="train.train_samples",
                severity="error",
            ))

        # S31: train_epochs / train_iters must be positive
        te = self._to_int(train_epochs)
        if te is not None and te <= 0:
            errors.append(ValidationIssue(
                code="S31",
                message="train_epochs must be greater than 0",
                field="train.train_epochs",
                severity="error",
            ))
        ti = self._to_int(train_iters)
        if ti is not None and ti <= 0:
            errors.append(ValidationIssue(
                code="S31",
                message="train_iters must be greater than 0",
                field="train.train_iters",
                severity="error",
            ))

        # S32: train_samples and rampup_batch_size are incompatible
        rampup = self._get(cfg, "train.rampup_batch_size")
        if not self._is_empty(train_samples) and not self._is_empty(rampup):
            errors.append(ValidationIssue(
                code="S32",
                message="rampup_batch_size is not supported with sample-based training (train_samples)",
                field="train.rampup_batch_size",
                severity="error",
            ))

        # S02: TP > 1 requires sequence_parallel
        tp = self._to_int(self._get(cfg, "model.tensor_model_parallel_size"))
        sp = self._to_bool(self._get(cfg, "model.sequence_parallel"))
        if tp is not None and tp > 1 and sp is not True:
            errors.append(ValidationIssue(
                code="S02",
                message="sequence_parallel must be true when tensor_model_parallel_size > 1",
                field="model.sequence_parallel",
                severity="error",
            ))

        # S02b: TP <= 1 or not set requires sequence_parallel to be false
        if (tp is None or tp <= 1) and sp is True:
            errors.append(ValidationIssue(
                code="S02b",
                message="sequence_parallel must be false when tensor_model_parallel_size is not set or is 1",
                field="model.sequence_parallel",
                severity="error",
            ))

        # S03: TP > 1 requires distributed optimizer
        if tp is not None and tp > 1:
            opt_dist = self._to_bool(self._get(cfg, "optimizer.use_distributed_optimizer"))
            ddp_dist = self._to_bool(self._get(cfg, "ddp.use_distributed_optimizer"))
            if opt_dist is not True and ddp_dist is not True:
                errors.append(ValidationIssue(
                    code="S03",
                    message="use_distributed_optimizer must be true when tensor_model_parallel_size > 1",
                    field="optimizer.use_distributed_optimizer",
                    severity="error",
                ))

        # S04: bf16 and float16 are mutually exclusive
        pipeline_dtype = self._get(cfg, "model.pipeline_dtype")
        bf16 = self._to_bool(self._get(cfg, "optimizer.bf16"))
        if isinstance(pipeline_dtype, str) and pipeline_dtype == "torch.float16" and bf16 is True:
            errors.append(ValidationIssue(
                code="S04",
                message="bf16 must be false when pipeline_dtype is float16, they cannot be used together",
                field="optimizer.bf16",
                severity="error",
            ))

        # S07 (model_type validation) removed per user request

        # S08: SFT requires learning rate (lr)
        if task_type == "SFT":
            lr = self._get(cfg, "optimizer.lr")
            if self._is_empty(lr):
                errors.append(ValidationIssue(
                    code="S08",
                    message="SFT training requires optimizer.lr to be set",
                    field="optimizer.lr",
                    severity="error",
                ))

        # S09: CPT requires learning rate (lr)
        if task_type == "CPT":
            lr = self._get(cfg, "optimizer.lr")
            if self._is_empty(lr):
                errors.append(ValidationIssue(
                    code="S09",
                    message="CPT training requires optimizer.lr to be set",
                    field="optimizer.lr",
                    severity="error",
                ))

        # S10: SFT requires training duration
        if task_type == "SFT":
            if self._is_empty(train_epochs) and self._is_empty(train_iters):
                errors.append(ValidationIssue(
                    code="S10",
                    message="SFT training requires either train_epochs or train_iters to be set",
                    field="train.train_epochs",
                    severity="error",
                ))

        # S11: CPT requires training duration
        if task_type == "CPT":
            if self._is_empty(train_epochs) and self._is_empty(train_iters):
                errors.append(ValidationIssue(
                    code="S11",
                    message="CPT training requires either train_epochs or train_iters to be set",
                    field="train.train_iters",
                    severity="error",
                ))

        # S14: TP must be a power of 2 (1/2/4/8)
        if tp is not None and (tp & (tp - 1)) != 0:
            errors.append(ValidationIssue(
                code="S14",
                message="tensor_model_parallel_size must be 1, 2, 4, 8......",
                field="model.tensor_model_parallel_size",
                severity="error",
            ))

        # S15: seq_length — no range restriction

        # S16: micro_batch_size >= 1
        mbs = self._to_int(self._get(cfg, "train.micro_batch_size"))
        if mbs is not None and mbs < 1:
            errors.append(ValidationIssue(
                code="S16",
                message="micro_batch_size must be at least 1",
                field="train.micro_batch_size",
                severity="error",
            ))

        # S22: recompute_method depends on recompute_granularity
        recompute_method = self._get(cfg, "model.recompute_method")
        recompute_granularity = self._get(cfg, "model.recompute_granularity")
        recompute_num_layers = self._get(cfg, "model.recompute_num_layers")
        if not self._is_empty(recompute_method) and self._is_empty(recompute_granularity):
            errors.append(ValidationIssue(
                code="S22",
                message="recompute_method requires recompute_granularity to be set first",
                field="model.recompute_method",
                severity="error",
            ))

        # S39: selective recompute requires recompute_num_layers to be null
        if isinstance(recompute_granularity, str) and recompute_granularity == "selective":
            if not self._is_empty(recompute_num_layers):
                errors.append(ValidationIssue(
                    code="S39",
                    message="recompute_num_layers must be null when recompute_granularity is 'selective'",
                    field="model.recompute_num_layers",
                    severity="error",
                ))

        # S40: full recompute requires recompute_num_layers >= 1
        if isinstance(recompute_granularity, str) and recompute_granularity == "full":
            rnl = self._to_int(recompute_num_layers)
            if rnl is None or rnl < 1:
                errors.append(ValidationIssue(
                    code="S40",
                    message="recompute_num_layers must be set to a positive integer (>= 1) "
                            "when recompute_granularity is 'full'",
                    field="model.recompute_num_layers",
                    severity="error",
                ))

        # S23: save_interval and save_epochs are mutually exclusive (save_epochs=false counts as unset)
        save_interval = self._get(cfg, "checkpoint.save_interval")
        save_epochs = self._to_bool(self._get(cfg, "checkpoint.save_epochs"))
        if not self._is_empty(save_interval) and save_epochs is True:
            errors.append(ValidationIssue(
                code="S23",
                message="checkpoint.save_interval and checkpoint.save_epochs cannot be set at the same time",
                field="checkpoint.save_interval",
                severity="error",
            ))

        # S24: save_interval and save_epochs cannot both be disabled (at least one must be enabled)
        if self._is_empty(save_interval) and save_epochs is False:
            errors.append(ValidationIssue(
                code="S24",
                message="checkpoint.save_interval and checkpoint.save_epochs cannot both be disabled",
                field="checkpoint.save_interval",
                severity="error",
            ))

        # S25: global_batch_size > 0
        gbs = self._to_int(self._get(cfg, "train.global_batch_size"))
        if gbs is not None and gbs <= 0:
            errors.append(ValidationIssue(
                code="S25",
                message="global_batch_size must be greater than 0",
                field="train.global_batch_size",
                severity="error",
            ))

        # S26: eval_interval > 0 when eval_iters > 0
        eval_interval = self._to_int(self._get(cfg, "train.eval_interval"))
        eval_iters = self._to_int(self._get(cfg, "train.eval_iters"))
        if eval_interval is not None and eval_interval <= 0 and eval_iters is not None and eval_iters > 0:
            errors.append(ValidationIssue(
                code="S26",
                message="eval_interval must be greater than 0",
                field="train.eval_interval",
                severity="error",
            ))

        # S27: lr_decay_style is required
        lr_decay_style = self._get(cfg, "scheduler.lr_decay_style")
        if self._is_empty(lr_decay_style):
            errors.append(ValidationIssue(
                code="S27",
                message="scheduler.lr_decay_style must be set",
                field="scheduler.lr_decay_style",
                severity="error",
            ))

        # S28: model.seq_length must match dataset.seq_length
        model_seq_length = self._to_int(self._get(cfg, "model.seq_length"))
        dataset_seq_length = self._to_int(self._get(cfg, "dataset.seq_length"))
        if model_seq_length is not None and dataset_seq_length is not None:
            if model_seq_length != dataset_seq_length:
                errors.append(ValidationIssue(
                    code="S28",
                    message=f"model.seq_length ({model_seq_length}) must match dataset.seq_length ({dataset_seq_length})",
                    field="model.seq_length",
                    severity="error",
                ))

        # S29: model.seq_length must match dataset.packed_sequence_specs.packed_sequence_size when packed sequences are used
        if model_seq_length is not None:
            packed_seq_size = self._to_int(
                self._get(cfg, "dataset.packed_sequence_specs.packed_sequence_size")
            )
            if packed_seq_size is not None and packed_seq_size > 0:
                if model_seq_length != packed_seq_size:
                    errors.append(ValidationIssue(
                        code="S29",
                        message=f"model.seq_length ({model_seq_length}) must match "
                                f"dataset.packed_sequence_specs.packed_sequence_size ({packed_seq_size})",
                        field="model.seq_length",
                        severity="error",
                    ))

        # S33: packed sequence requires micro_batch_size == 1
        packed_seq_size_val = self._to_int(
            self._get(cfg, "dataset.packed_sequence_specs.packed_sequence_size")
        )
        if packed_seq_size_val is not None and packed_seq_size_val > 0 and mbs is not None and mbs > 1:
            suggested_gbs = gbs // mbs if gbs and mbs else None
            suggested_pss = packed_seq_size_val * mbs
            msg = (
                f"micro_batch_size must be 1 when using packed sequences, "
                f"but got {mbs}."
            )
            if suggested_gbs is not None:
                msg += (
                    f" Suggested fix: set micro_batch_size=1, "
                    f"global_batch_size={suggested_gbs}, "
                    f"packed_sequence_size={suggested_pss}"
                )
            errors.append(ValidationIssue(
                code="S33",
                message=msg,
                field="train.micro_batch_size",
                severity="error",
            ))

        # S34: pack_sequences_in_batch requires micro_batch_size > 1
        pack_in_batch = self._to_bool(
            self._get(cfg, "dataset.dataset_kwargs.pack_sequences_in_batch")
        )
        if pack_in_batch is True and mbs is not None and mbs <= 1:
            errors.append(ValidationIssue(
                code="S34",
                message="micro_batch_size must be greater than 1 when pack_sequences_in_batch is enabled",
                field="train.micro_batch_size",
                severity="error",
            ))

        # S35: CP > 1 requires seq_length divisible by 2 * CP
        cp = self._to_int(self._get(cfg, "model.context_parallel_size"))
        if cp is not None and cp > 1 and model_seq_length is not None:
            if model_seq_length % (2 * cp) != 0:
                errors.append(ValidationIssue(
                    code="S35",
                    message=f"seq_length ({model_seq_length}) must be divisible by "
                            f"2 * context_parallel_size ({2 * cp}) when context parallelism is used",
                    field="model.seq_length",
                    severity="error",
                ))

        # S36: cannot mix iteration-based and sample-based scheduler fields
        lr_decay_iters = self._get(cfg, "scheduler.lr_decay_iters")
        lr_warmup_iters = self._get(cfg, "scheduler.lr_warmup_iters")
        lr_wsd_decay_iters = self._get(cfg, "scheduler.lr_wsd_decay_iters")
        lr_decay_samples = self._get(cfg, "scheduler.lr_decay_samples")
        lr_warmup_samples = self._get(cfg, "scheduler.lr_warmup_samples")
        lr_wsd_decay_samples = self._get(cfg, "scheduler.lr_wsd_decay_samples")

        def _is_set_nonzero(val: Any) -> bool:
            if self._is_empty(val):
                return False
            v = self._to_int(val)
            return v is not None and v != 0

        has_iter_fields = any(_is_set_nonzero(v) for v in [lr_decay_iters, lr_warmup_iters, lr_wsd_decay_iters])
        has_sample_fields = any(_is_set_nonzero(v) for v in [lr_decay_samples, lr_warmup_samples, lr_wsd_decay_samples])
        if has_iter_fields and has_sample_fields:
            errors.append(ValidationIssue(
                code="S36",
                message="Cannot mix iteration-based (lr_decay_iters, lr_warmup_iters, lr_wsd_decay_iters) "
                        "and sample-based (lr_decay_samples, lr_warmup_samples, lr_wsd_decay_samples) "
                        "scheduler fields — use one or the other",
                field="scheduler.lr_decay_iters",
                severity="error",
            ))

        # S37: lr_warmup_fraction is mutually exclusive with lr_warmup_iters / lr_warmup_samples
        lr_warmup_frac = self._get(cfg, "scheduler.lr_warmup_fraction")
        if not self._is_empty(lr_warmup_frac):
            if _is_set_nonzero(lr_warmup_iters) or _is_set_nonzero(lr_warmup_samples):
                errors.append(ValidationIssue(
                    code="S37",
                    message="lr_warmup_fraction cannot be used together with lr_warmup_iters or lr_warmup_samples "
                            "— use exactly one warmup specification method",
                    field="scheduler.lr_warmup_fraction",
                    severity="error",
                ))

        # S38: world_size must be divisible by TP * PP * CP
        if instances is not None and gpu_per_node is not None:
            world_size = instances * gpu_per_node
            pp = self._to_int(self._get(cfg, "model.pipeline_model_parallel_size")) or 1
            cp_val = self._to_int(self._get(cfg, "model.context_parallel_size")) or 1
            tp_val = tp or 1
            total_model_parallel = tp_val * pp * cp_val
            if total_model_parallel > 0 and world_size % total_model_parallel != 0:
                errors.append(ValidationIssue(
                    code="S38",
                    message=f"world_size ({instances} instances × {gpu_per_node} GPUs = {world_size}) "
                            f"is not divisible by TP×PP×CP ({tp_val}×{pp}×{cp_val}={total_model_parallel}). "
                            f"Adjust instances or parallelism settings so that "
                            f"world_size is a multiple of {total_model_parallel}",
                    field="instances",
                    severity="error",
                ))

    # ─── Soft constraints W01, W07-W10 ────────────────────────────────────

    def _check_warnings(self, cfg: dict, warnings: list[ValidationIssue]) -> None:

        tp = self._to_int(self._get(cfg, "model.tensor_model_parallel_size")) or 1
        pp = self._to_int(self._get(cfg, "model.pipeline_model_parallel_size")) or 1
        mbs = self._to_int(self._get(cfg, "train.micro_batch_size")) or 1
        gbs = self._to_int(self._get(cfg, "train.global_batch_size"))

        # W01: global_batch_size not divisible
        if gbs is not None and gbs > 0:
            divisor = tp * pp * mbs
            if divisor > 0 and gbs % divisor != 0:
                warnings.append(ValidationIssue(
                    code="W01",
                    message=f"global_batch_size is not divisible by TP*PP*micro_batch_size, "
                            f"some GPUs may be idle. Consider using a multiple of {divisor}",
                    field="train.global_batch_size",
                    severity="warning",
                ))

        # W07: warmup fraction too large
        warmup = self._to_float(self._get(cfg, "scheduler.lr_warmup_fraction"))
        if warmup is not None and warmup > 0.05:
            warnings.append(ValidationIssue(
                code="W07",
                message="lr_warmup_fraction is recommended to be no more than 0.05, a large value may affect convergence",
                field="scheduler.lr_warmup_fraction",
                severity="warning",
            ))

        # W08: eval config contradiction
        eval_interval = self._to_int(self._get(cfg, "train.eval_interval"))
        eval_iters = self._to_int(self._get(cfg, "train.eval_iters"))
        if eval_interval is not None and eval_interval > 0 and eval_iters is not None and eval_iters == 0:
            warnings.append(ValidationIssue(
                code="W08",
                message="eval_interval is set but eval_iters is 0, evaluation will be skipped",
                field="train.eval_iters",
                severity="warning",
            ))

        # W09: checkpoint save interval too large
        save_interval = self._to_int(self._get(cfg, "checkpoint.save_interval"))
        if save_interval is not None and save_interval > 10000:
            warnings.append(ValidationIssue(
                code="W09",
                message="Checkpoint save_interval is large, recommend no more than 10000 steps to avoid losing training progress",
                field="checkpoint.save_interval",
                severity="warning",
            ))

        # W10: adam_eps too small
        optimizer_type = self._get(cfg, "optimizer.optimizer")
        adam_eps = self._to_float(self._get(cfg, "optimizer.adam_eps"))
        if isinstance(optimizer_type, str) and optimizer_type.lower() in ("adam", "adamw"):
            if adam_eps is not None and adam_eps < 1e-8:
                warnings.append(ValidationIssue(
                    code="W10",
                    message="adam_eps below 1e-8 may cause numerical instability, recommend at least 1e-8",
                    field="optimizer.adam_eps",
                    severity="warning",
                ))

        # W11: seq_length is not a power of 2
        model_seq = self._to_int(self._get(cfg, "model.seq_length"))
        if model_seq is not None and model_seq > 0 and (model_seq & (model_seq - 1)) != 0:
            warnings.append(ValidationIssue(
                code="W11",
                message=f"seq_length ({model_seq}) is not a power of 2, "
                        f"which may reduce GPU compute efficiency (tensor core alignment). "
                        f"Common values: 1024, 2048, 4096, 8192",
                field="model.seq_length",
                severity="warning",
            ))

    # ─── Informational tips I03-I08 ───────────────────────────────────────

    def _check_infos(self, cfg: dict, infos: list[ValidationIssue]) -> None:

        # I03: weight_decay too small
        weight_decay = self._to_float(self._get(cfg, "optimizer.weight_decay"))
        if weight_decay is not None and weight_decay < 0.001:
            infos.append(ValidationIssue(
                code="I03",
                message="weight_decay is very small, recommend at least 0.001 for effective regularization",
                field="optimizer.weight_decay",
                severity="info",
            ))

        # I04: clip_grad too small
        clip_grad = self._to_float(self._get(cfg, "optimizer.clip_grad"))
        if clip_grad is not None and clip_grad < 0.1:
            infos.append(ValidationIssue(
                code="I04",
                message="clip_grad is very small, which may limit parameter updates. Recommend at least 0.1",
                field="optimizer.clip_grad",
                severity="info",
            ))

        # I05: clip_grad too large
        if clip_grad is not None and clip_grad > 10.0:
            infos.append(ValidationIssue(
                code="I05",
                message="clip_grad is very large, which may not effectively prevent gradient explosion. Recommend no more than 10.0",
                field="optimizer.clip_grad",
                severity="info",
            ))

        # I06: random seed not set
        seed = self._get(cfg, "rng.seed")
        if self._is_empty(seed):
            infos.append(ValidationIssue(
                code="I06",
                message="Consider setting rng.seed to ensure experiment reproducibility",
                field="rng.seed",
                severity="info",
            ))

        # I08: num_workers is 0
        num_workers = self._to_int(self._get(cfg, "dataset.num_workers"))
        if num_workers is not None and num_workers == 0:
            infos.append(ValidationIssue(
                code="I08",
                message="num_workers is 0, data loading may become a bottleneck. Recommend setting to 4-8",
                field="dataset.num_workers",
                severity="info",
            ))


_TRAIN_DURATION_KEYS = ("train_iters", "train_samples", "train_epochs")


def nullify_exclusive_train_duration(yaml_cfg: dict) -> None:
    """When one of train_iters/train_samples/train_epochs is set, null the others.

    Framework recipes may inject defaults (e.g. train_iters=100). If the user's
    YAML only sets train_epochs without explicitly nulling train_iters, the
    recipe default survives OmegaConf.merge and causes a runtime assertion.
    """
    if not isinstance(yaml_cfg, dict):
        return
    train = yaml_cfg.get("train")
    if not isinstance(train, dict):
        return
    active = [k for k in _TRAIN_DURATION_KEYS if train.get(k) is not None]
    if len(active) != 1:
        return
    for k in _TRAIN_DURATION_KEYS:
        if k not in active:
            train[k] = None


def normalize_megatron_checkpoint_config(yaml_cfg: dict) -> None:
    """Ensure checkpoint.save_interval is always explicitly set.

    If checkpoint.save_interval is missing from the YAML, set it to None
    (will be dumped as null in YAML). This prevents ambiguity where both
    save_interval and save_epochs can be absent/disabled.
    """
    if not isinstance(yaml_cfg, dict):
        return
    ckpt = yaml_cfg.get("checkpoint")
    if not isinstance(ckpt, dict):
        return
    if "save_interval" not in ckpt:
        ckpt["save_interval"] = None
