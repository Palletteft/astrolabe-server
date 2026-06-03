import sys
from pathlib import Path


PIPELINE_DIR = Path(__file__).resolve().parents[2] / "exp_docker_files" / "megatron" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from pipeline_config import AISConfig, DistributedConfig, ModelConfig, PathsConfig, PipelineConfig
import pipeline_steps


class DummyLog:
    def step(self, *_args):
        pass

    def info(self, *_args):
        pass

    def success(self, *_args):
        pass

    def warn(self, *_args):
        pass

    def error(self, *_args):
        pass


def test_upload_adds_megatron_final_artifact_without_replacing_hf_primary(monkeypatch, tmp_path):
    hf_export = tmp_path / "hf_export"
    hf_export.mkdir()
    megatron_checkpoint = tmp_path / "megatron_checkpoint"
    megatron_checkpoint.mkdir()

    cfg = PipelineConfig(
        model=ModelConfig(name="qwen", peft="none"),
        distributed=DistributedConfig(),
        paths=PathsConfig(
            shared_dir=tmp_path,
            checkpoint_save=str(megatron_checkpoint),
        ),
        ais=AISConfig(
            exp_id="1",
            run_id="2",
            upload_model_id="39660",
            upload_version_name="qwen-output",
            project="100476",
        ),
        dry_run=False,
    )

    commands = []

    def fake_run_cmd(cmd, _log, dry_run=False):
        commands.append(cmd)
        upload_file = cmd[cmd.index("--file") + 1]
        if upload_file == str(hf_export):
            return 0, "successfully create version info. id: 66460"
        if upload_file == str(megatron_checkpoint):
            return 0, "successfully create version info. id: 66461"
        return 1, ""

    monkeypatch.setattr(pipeline_steps, "run_cmd", fake_run_cmd)

    ret = pipeline_steps.step_5_upload(cfg, DummyLog(), str(hf_export))

    assert ret == 0
    assert cfg.ais.upload_version_id == "66460"
    assert cfg.ais.upload_megatron_version_id == "66461"
    assert commands[0][commands[0].index("--version_name") + 1] == "qwen-output"
    assert commands[1][commands[1].index("--version_name") + 1] == "qwen-output-megatron"

    output_models = pipeline_steps.build_output_models_for_post_process(cfg)
    assert output_models == [
        {
            "ais_model_id": "39660",
            "ais_model_version": "66461",
            "checkpoint_step": 0,
            "model_format": "megatron",
        },
        {
            "ais_model_id": "39660",
            "ais_model_version": "66460",
            "checkpoint_step": 0,
            "model_format": "huggingface",
        },
    ]
