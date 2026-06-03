"""Unit tests for MegatronConfigValidator — rules S29-S37."""
import pytest
import yaml

from app.services.experiments.megatron_config_validator import MegatronConfigValidator


def _make_config_list(cfg: dict) -> list[dict]:
    """Wrap a config dict into the training_config_list format expected by the validator."""
    return [{"file_name": "test.yaml", "file_content": yaml.dump(cfg)}]


def _validate(cfg: dict, task_type: str = "SFT", instances: int | None = None, gpu_per_node: int | None = None) -> dict:
    """Run validation and return result as dict with errors/warnings/infos lists."""
    validator = MegatronConfigValidator()
    result = validator.validate(
        training_config_list=_make_config_list(cfg),
        task_type=task_type,
        framework="megatron",
        instances=instances,
        gpu_per_node=gpu_per_node,
    )
    return {
        "errors": [e.code for e in result.errors],
        "warnings": [w.code for w in result.warnings],
        "infos": [i.code for i in result.infos],
    }


# ── S29: train_iters / train_samples / train_epochs mutual exclusion ────


class TestS29:
    def test_two_set_triggers_error(self):
        cfg = {
            "train": {"train_iters": 1000, "train_samples": 5000, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S29" in result["errors"]

    def test_all_three_set_triggers_error(self):
        cfg = {
            "train": {"train_iters": 1000, "train_samples": 5000, "train_epochs": 3, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S29" in result["errors"]

    def test_single_set_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S29" not in result["errors"]

    def test_null_values_not_counted(self):
        """Explicit null should be treated as unset."""
        cfg = {
            "train": {"train_epochs": 1, "train_iters": None, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S29" not in result["errors"]


# ── S30: train_samples must be positive ──────────────────────────────────


class TestS30:
    def test_zero_triggers_error(self):
        cfg = {
            "train": {"train_samples": 0, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S30" in result["errors"]

    def test_negative_triggers_error(self):
        cfg = {
            "train": {"train_samples": -10, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S30" in result["errors"]

    def test_positive_no_error(self):
        cfg = {
            "train": {"train_samples": 5000, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S30" not in result["errors"]


# ── S31: train_epochs / train_iters must be positive ────────────────────


class TestS31:
    def test_zero_train_epochs_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 0, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S31" in result["errors"]

    def test_negative_train_iters_triggers_error(self):
        cfg = {
            "train": {"train_iters": -5, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S31" in result["errors"]

    def test_positive_values_no_error(self):
        cfg = {
            "train": {"train_epochs": 3, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S31" not in result["errors"]


# ── S32: train_samples + rampup_batch_size incompatible ─────────────────


class TestS32:
    def test_both_set_triggers_error(self):
        cfg = {
            "train": {"train_samples": 5000, "rampup_batch_size": [16, 8, 300000], "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S32" in result["errors"]

    def test_rampup_without_samples_no_error(self):
        cfg = {
            "train": {"train_iters": 1000, "rampup_batch_size": [16, 8, 300000], "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S32" not in result["errors"]


# ── S33: packed sequence requires micro_batch_size == 1 ─────────────────


class TestS33:
    def test_packed_seq_with_mbs_gt_1_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 2},
            "model": {"seq_length": 4096},
            "dataset": {
                "seq_length": 4096,
                "packed_sequence_specs": {"packed_sequence_size": 4096},
            },
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S33" in result["errors"]

    def test_packed_seq_with_mbs_1_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 4096},
            "dataset": {
                "seq_length": 4096,
                "packed_sequence_specs": {"packed_sequence_size": 4096},
            },
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S33" not in result["errors"]

    def test_no_packed_seq_with_mbs_gt_1_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 4},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S33" not in result["errors"]

    def test_error_message_includes_suggestion(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 4},
            "model": {"seq_length": 4096},
            "dataset": {
                "seq_length": 4096,
                "packed_sequence_specs": {"packed_sequence_size": 4096},
            },
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        validator = MegatronConfigValidator()
        result = validator.validate(
            training_config_list=_make_config_list(cfg),
            task_type="SFT",
            framework="megatron",
        )
        s33_errors = [e for e in result.errors if e.code == "S33"]
        assert len(s33_errors) == 1
        assert "global_batch_size=8" in s33_errors[0].message
        assert "packed_sequence_size=16384" in s33_errors[0].message


# ── S34: pack_sequences_in_batch requires micro_batch_size > 1 ──────────


class TestS34:
    def test_pack_in_batch_with_mbs_1_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "dataset": {"dataset_kwargs": {"pack_sequences_in_batch": True}},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S34" in result["errors"]

    def test_pack_in_batch_with_mbs_gt_1_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 4},
            "dataset": {"dataset_kwargs": {"pack_sequences_in_batch": True}},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S34" not in result["errors"]

    def test_pack_in_batch_false_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "dataset": {"dataset_kwargs": {"pack_sequences_in_batch": False}},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S34" not in result["errors"]


# ── S35: CP > 1 requires seq_length % (2 * CP) == 0 ────────────────────


class TestS35:
    def test_not_divisible_triggers_error(self):
        # 1001 % (2*4) = 1001 % 8 = 1 != 0
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 1001, "context_parallel_size": 4},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S35" in result["errors"]

    def test_divisible_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 4096, "context_parallel_size": 4},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S35" not in result["errors"]

    def test_cp_1_no_check(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 1000, "context_parallel_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S35" not in result["errors"]


# ── S36: cannot mix iteration-based and sample-based scheduler fields ───


class TestS36:
    def test_mixed_fields_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_decay_iters": 500,
                "lr_warmup_samples": 1000,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S36" in result["errors"]

    def test_only_iter_fields_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_decay_iters": 500,
                "lr_warmup_iters": 100,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S36" not in result["errors"]

    def test_only_sample_fields_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_decay_samples": 5000,
                "lr_warmup_samples": 1000,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S36" not in result["errors"]

    def test_zero_values_not_counted(self):
        """Fields set to 0 should not be treated as 'active'."""
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_decay_iters": 500,
                "lr_warmup_samples": 0,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S36" not in result["errors"]


# ── S37: lr_warmup_fraction mutually exclusive with lr_warmup_iters/samples


class TestS37:
    def test_fraction_with_iters_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_warmup_fraction": 0.05,
                "lr_warmup_iters": 100,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S37" in result["errors"]

    def test_fraction_with_samples_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_warmup_fraction": 0.05,
                "lr_warmup_samples": 5000,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S37" in result["errors"]

    def test_fraction_alone_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_warmup_fraction": 0.05,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S37" not in result["errors"]

    def test_iters_alone_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_warmup_iters": 100,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S37" not in result["errors"]

    def test_fraction_with_zero_iters_no_error(self):
        """lr_warmup_iters=0 should not conflict with fraction."""
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "scheduler": {
                "lr_decay_style": "cosine",
                "lr_warmup_fraction": 0.05,
                "lr_warmup_iters": 0,
            },
            "optimizer": {"finetune_lr": 1e-5},
        }
        result = _validate(cfg)
        assert "S37" not in result["errors"]


# ── W11: seq_length not a power of 2 ────────────────────────────────────


class TestW11:
    def test_non_power_of_2_triggers_warning(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 5000},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "W11" in result["warnings"]

    def test_power_of_2_no_warning(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"seq_length": 4096},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "W11" not in result["warnings"]

    def test_various_powers_of_2(self):
        for sl in [1024, 2048, 4096, 8192, 16384]:
            cfg = {
                "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
                "model": {"seq_length": sl},
                "optimizer": {"finetune_lr": 1e-5},
                "scheduler": {"lr_decay_style": "cosine"},
            }
            result = _validate(cfg)
            assert "W11" not in result["warnings"], f"seq_length={sl} should not warn"


# ── S38: world_size must be divisible by TP * PP * CP ───────────────────


class TestS38:
    def _base_cfg(self, tp=1, pp=1, cp=1):
        return {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {
                "seq_length": 4096,
                "tensor_model_parallel_size": tp,
                "pipeline_model_parallel_size": pp,
                "context_parallel_size": cp,
                "sequence_parallel": tp > 1,
            },
            "dataset": {"seq_length": 4096},
            "optimizer": {"finetune_lr": 1e-5, "use_distributed_optimizer": True, "bf16": True},
            "scheduler": {"lr_decay_style": "cosine"},
        }

    def test_not_divisible_triggers_error(self):
        # 1 instance * 8 GPUs = 8 world_size, TP=4 * PP=3 * CP=1 = 12, 8 % 12 != 0
        cfg = self._base_cfg(tp=4, pp=3, cp=1)
        result = _validate(cfg, instances=1, gpu_per_node=8)
        assert "S38" in result["errors"]

    def test_divisible_no_error(self):
        # 3 instances * 8 GPUs = 24 world_size, TP=4 * PP=1 * CP=1 = 4, 24 % 4 = 0
        cfg = self._base_cfg(tp=4, pp=1, cp=1)
        result = _validate(cfg, instances=3, gpu_per_node=8)
        assert "S38" not in result["errors"]

    def test_with_cp(self):
        # 2 instances * 8 GPUs = 16, TP=4 * PP=1 * CP=2 = 8, 16 % 8 = 0
        cfg = self._base_cfg(tp=4, pp=1, cp=2)
        result = _validate(cfg, instances=2, gpu_per_node=8)
        assert "S38" not in result["errors"]

    def test_with_cp_not_divisible(self):
        # 1 instance * 8 GPUs = 8, TP=4 * PP=1 * CP=3 = 12, 8 % 12 != 0
        cfg = self._base_cfg(tp=4, pp=1, cp=3)
        result = _validate(cfg, instances=1, gpu_per_node=8)
        assert "S38" in result["errors"]

    def test_missing_instances_skips(self):
        cfg = self._base_cfg(tp=4, pp=3, cp=1)
        result = _validate(cfg, instances=None, gpu_per_node=8)
        assert "S38" not in result["errors"]

    def test_missing_gpu_per_node_skips(self):
        cfg = self._base_cfg(tp=4, pp=3, cp=1)
        result = _validate(cfg, instances=1, gpu_per_node=None)
        assert "S38" not in result["errors"]

    def test_error_message_is_descriptive(self):
        cfg = self._base_cfg(tp=4, pp=3, cp=1)
        validator = MegatronConfigValidator()
        res = validator.validate(
            training_config_list=_make_config_list(cfg),
            task_type="SFT",
            framework="megatron",
            instances=1,
            gpu_per_node=8,
        )
        s38_errors = [e for e in res.errors if e.code == "S38"]
        assert len(s38_errors) == 1
        msg = s38_errors[0].message
        assert "1 instances" in msg
        assert "8 GPUs" in msg
        assert "4×3×1=12" in msg


# ── S39: selective recompute requires recompute_num_layers/method to be null ──


class TestS39:
    def test_selective_with_num_layers_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "selective", "recompute_num_layers": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S39" in result["errors"]

    def test_selective_with_null_num_layers_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "selective", "recompute_num_layers": None},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S39" not in result["errors"]

    def test_selective_without_num_layers_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "selective"},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S39" not in result["errors"]

    def test_full_with_num_layers_no_error(self):
        """recompute_granularity: full with recompute_num_layers should NOT trigger S39."""
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S39" not in result["errors"]


# ── S40: full recompute requires recompute_num_layers >= 1 ───────────────


class TestS40:
    def test_full_with_null_num_layers_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": None},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" in result["errors"]

    def test_full_with_zero_num_layers_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 0},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" in result["errors"]

    def test_full_without_num_layers_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform"},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" in result["errors"]

    def test_full_with_valid_num_layers_no_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" not in result["errors"]

    def test_full_with_negative_num_layers_triggers_error(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": -1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" in result["errors"]

    def test_selective_does_not_trigger_s40(self):
        cfg = {
            "train": {"train_epochs": 1, "global_batch_size": 32, "micro_batch_size": 1},
            "model": {"recompute_granularity": "selective"},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        assert "S40" not in result["errors"]


# ── Non-megatron framework should skip validation ───────────────────────


class TestNonMegatron:
    def test_non_megatron_returns_empty(self):
        validator = MegatronConfigValidator()
        result = validator.validate(
            training_config_list=_make_config_list({"train": {"train_iters": -1}}),
            task_type="SFT",
            framework="compass-factory",
        )
        assert len(result.errors) == 0

    def test_megatron_debug_still_validates(self):
        cfg = {
            "train": {"train_iters": 1000, "train_samples": 5000, "global_batch_size": 32, "micro_batch_size": 1},
            "optimizer": {"finetune_lr": 1e-5},
            "scheduler": {"lr_decay_style": "cosine"},
        }
        result = _validate(cfg)
        # megatron-debug should still be validated
        validator = MegatronConfigValidator()
        debug_result = validator.validate(
            training_config_list=_make_config_list(cfg),
            task_type="SFT",
            framework="megatron-debug",
        )
        assert "S29" in [e.code for e in debug_result.errors]


# ── _nullify_exclusive_train_duration ────────────────────────────────────

from app.services.experiments.megatron_config_validator import nullify_exclusive_train_duration


class TestNullifyExclusiveTrainDuration:

    def test_epochs_set_nullifies_others(self):
        cfg = {"train": {"train_epochs": 1, "train_iters": None, "train_samples": None}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_epochs"] == 1
        assert cfg["train"]["train_iters"] is None
        assert cfg["train"]["train_samples"] is None

    def test_epochs_set_adds_missing_keys(self):
        cfg = {"train": {"train_epochs": 1}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_epochs"] == 1
        assert cfg["train"]["train_iters"] is None
        assert cfg["train"]["train_samples"] is None

    def test_iters_set_nullifies_others(self):
        cfg = {"train": {"train_iters": 100}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_iters"] == 100
        assert cfg["train"]["train_epochs"] is None
        assert cfg["train"]["train_samples"] is None

    def test_samples_set_nullifies_others(self):
        cfg = {"train": {"train_samples": 5000}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_samples"] == 5000
        assert cfg["train"]["train_iters"] is None
        assert cfg["train"]["train_epochs"] is None

    def test_none_set_does_nothing(self):
        cfg = {"train": {"train_iters": None, "train_epochs": None}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_iters"] is None
        assert cfg["train"]["train_epochs"] is None
        assert "train_samples" not in cfg["train"]

    def test_multiple_set_does_nothing(self):
        """If S29 would fire, don't alter the config — let the validator report it."""
        cfg = {"train": {"train_iters": 100, "train_epochs": 1}}
        nullify_exclusive_train_duration(cfg)
        assert cfg["train"]["train_iters"] == 100
        assert cfg["train"]["train_epochs"] == 1

    def test_no_train_section_does_nothing(self):
        cfg = {"model": {"hidden_size": 1024}}
        nullify_exclusive_train_duration(cfg)
        assert "train" not in cfg

    def test_non_dict_input_does_nothing(self):
        nullify_exclusive_train_duration("not a dict")
        nullify_exclusive_train_duration(None)
