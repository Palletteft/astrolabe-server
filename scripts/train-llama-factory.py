#!/usr/bin/env python3
import json
import logging
import os
import subprocess
import sys
import time
import shutil
import tempfile
import re
import requests
import yaml
import tensorboard
from pathlib import Path
from typing import Any, List
from llamafactory.cli import main as train_main
from datasets.compass import compass_load_dataset

def setup_compass_env():
    """根据 COMPASS_ADMIN_ENV 统一设置 COMPASS_ENDPOINT 和 COMPASS_ADMIN_API_KEY。"""
    _env = os.environ.get("COMPASS_ADMIN_ENV", "")
    if _env == "live":
        os.environ.setdefault("COMPASS_ENDPOINT", "https://compass.llm.shopee.io/astrolabe")
    else:
        os.environ.setdefault("COMPASS_ENDPOINT", "https://compass.llm.test.shopee.io/astrolabe")
    os.environ.setdefault("COMPASS_ADMIN_API_KEY", "95493055-35ee-4ae0-bc34-8d73cdfcf25f")

setup_compass_env()
COMPASS_SERVER = os.environ["COMPASS_ENDPOINT"]
ASTROLABE_API = COMPASS_SERVER + "/api/v1"
EXP_AUTH = {"Authorization": f"Bearer {os.environ.get('COMPASS_ADMIN_API_KEY', '')}"}
DATASET_TOKEN = os.environ.get("COMPASS_ADMIN_API_KEY", "")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# 从 server 拉实验配置
def get_exp_config(run_id: str, exp_id: str) -> dict[str, Any]:
    resp = requests.get(
        f"{ASTROLABE_API}/experiments/{exp_id}/runs/{run_id}",
        headers=EXP_AUTH,
    )
    resp.raise_for_status()
    return resp.json()

# 把实验配置写入容器
def apply_training_config(response: dict, yaml_path: Path) -> dict[str, Any]:
    yaml_content: str | None = None
    for item in json.loads(response.get("data").get("training_config_list")):
        yaml_content = (item or {}).get("file_content")

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

# 根据 schema_format 生成 LlamaFactory dataset_info.json 的格式描述
# save_path: 指向包含多个 config 数据的目录路径（字符串，不是列表）
def _build_dataset_info_entry(save_path: str, schema_format: str) -> dict:
    entry = {"file_name": save_path}

    if schema_format == "sharegpt":
        entry.update({
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
            },
        })
    elif schema_format == "openai":
        entry.update({
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        })
    elif schema_format == "claude":
        entry.update({
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "system": "system"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        })
    elif schema_format == "gemini":
        # TODO: gemini 格式含嵌套 parts 结构，需要预处理转换
        pass
    elif schema_format == "alpaca":
        entry.update({
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        })
    elif schema_format == "llamafactory":
        entry.update({
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "system_tag": "system",
            },
        })
    elif schema_format == "preference":
        entry.update({
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {"chosen": "chosen", "rejected": "rejected"},
        })
    elif schema_format == "llava":
        entry.update({
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
            },
        })

    return entry

# 下载数据集并生成 data/dataset_info.json
def prepare_datasets(exp_config: dict, token: str) -> None:
    dataset_list_raw = exp_config.get("data", {}).get("dataset_list", "[]")
    dataset_list = json.loads(dataset_list_raw)

    data_dir = Path("/home/work/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_info = {}

    for ds in dataset_list:
        repo_name = ds.get("repo_name", "")
        version = ds.get("version", "")
        configs = ds.get("configs", ["default"])
        schema_format = ds.get("schema_format", "")

        # 为每个 repo 创建一个子目录，用于存放多个 config 的数据
        repo_dir_name = repo_name.replace("/", "_")
        repo_dir = data_dir / repo_dir_name
        repo_dir.mkdir(parents=True, exist_ok=True)

        for config in configs:
            name = config
            dataset = compass_load_dataset(repo_name, name=name, revision=version, token=token)
            # 构建要保存的 dataset 列表（方便后续扩展多个 split）
            target_datasets = []
            # 判断是否为 DatasetDict (它表现得像 dict)
            if isinstance(dataset, dict):
                # 1. 优先尝试取 'train'
                if "train" in dataset:
                    target_datasets.append(("train", dataset["train"]))
                # 2. 如果没有 'train'，取第一个可用的 split
                else:
                    first_key = list(dataset.keys())[0]
                    target_datasets.append((first_key, dataset[first_key]))
                    log.warning(f"No 'train' split found for {repo_name}, using '{first_key}' instead.")
            else:
                # 如果本来就是单个 Dataset 对象，直接赋值
                target_datasets.append(("train", dataset))

            # 保存所有 dataset
            config_suffix = config if config != "default" else "default"
            for split_name, target_dataset in target_datasets:
                save_path = str(repo_dir / f"{config_suffix}_{split_name}.json")
                target_dataset.to_json(save_path)
                log.info(f"Dataset {repo_name} (config={config}, split={split_name}) saved to {save_path} (schema_format={schema_format})")

        # file_name 指向目录，LlamaFactory 会自动加载目录下所有文件
        dataset_info[repo_name] = _build_dataset_info_entry(repo_dir_name, schema_format)

    with open(data_dir / "dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=2)

# 更新实验结果
def update_experiment_run(exp_id: str, run_id: str, request: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(
        f"{ASTROLABE_API}/experiments/{exp_id}/runs/{run_id}",
        json=request,
        headers={**EXP_AUTH, "Content-Type": "application/json"},
    )
    resp.raise_for_status()
    return resp.json()

# 上传产物到 model repo
def upload_model_to_ais(model_id: str, project: str, version_name: str, file_path: str) -> dict[str, Any]:
    cmd = [
        "ais", "model", "upload",
        "--model_id", str(model_id),
        "--project", str(project),
        "--version_name", version_name,
        "--file", file_path,
    ]
    log.info("ais model upload cmd: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    log.info("ais model upload stdout: %s", result.stdout)
    if result.stderr:
        log.warning("ais model upload stderr: %s", result.stderr)
    # 从输出中提取 version id，格式: "successfully create version info. id: 3905"
    combined_output = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"successfully create version info\.\s*id:\s*(\d+)", combined_output)
    if match:
        return {"version_id": match.group(1)}

    log.warning("Failed to extract version_id from ais upload output")
    raise RuntimeError("AIS model upload failed: no version_id in output")

# 执行训练, 拦截 sys.exit 避免训练结束后进程退出，因为还要上传产物
def run_training(config_yaml: Path) -> None:
    cmd = ["llamafactory-cli", "train", str(config_yaml)]
    _argv, _exit = sys.argv, sys.exit
    _train_exit_code = [0]

    def _no_exit(code=0):
        _train_exit_code[0] = code if code is not None else 0
        raise SystemExit(_train_exit_code[0])

    sys.argv = [cmd[0], "train", str(config_yaml)]
    sys.exit = _no_exit
    try:
        train_main()
    except SystemExit as e:
        _train_exit_code[0] = e.code
    finally:
        sys.argv, sys.exit = _argv, _exit

# 更新实验结果
def find_model_config(output_dir: Path, yaml_path: Path) -> Path:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    finetuning_type = cfg.get("finetuning_type", "lora")
    if finetuning_type in ("lora"):
        return output_dir / "adapter_config.json"
    return output_dir / "config.json"


def update_exp(
    run_id: str,
    exp_id: str,
    model_id: str,
    version_id: str,
    config_path: str | None = None,
    checkpoint_versions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    with open(config_path) as f:
        cfg = json.load(f)

    output_models: list[dict[str, Any]] = [
        {
            "ais_model_id": model_id,
            "ais_model_version": version_id,
            "checkpoint_step": 0,
        }
    ]
    if checkpoint_versions:
        output_models.extend(checkpoint_versions)

    return update_experiment_run(exp_id=exp_id, run_id=run_id, request={
        "ais_experiment_id": exp_id,
        "ais_experiment_run_id": run_id,
        "status": 2,
        "completed_at": int(time.time()),
        "output_models": output_models,
        "model_config": cfg,
    })

def main():
    subprocess.run(
        [
            "ais", "login",
            "--email", "zhengchen@shopee.com",
            "--token", "ilvxkawqdbxFujlEuDEeEBgwcgldryAw",
            "--host", "https://ais.mlp.shopee.io",
        ],
        capture_output=True,
        text=True,
        env=os.environ,
    )

    run_id = os.environ.get("AIS_RUN_ID")
    exp_id = os.environ.get("AIP_EXP_ID")

    try:
        # 拉实验配置
        os.chdir("/home/work")
        exp_config = get_exp_config(run_id, exp_id)
        yaml_path = Path("/home/work") / f"llama-factory-{exp_id}-{run_id}.yaml"
        apply_training_config(exp_config, yaml_path)

        # 下载数据集
        prepare_datasets(exp_config, token=DATASET_TOKEN)

        # 下载 base model
        base_model = exp_config.get("data").get("base_model")
        version_id = base_model.get("ais_version_id", "")
        subprocess.run(
            [
                "ais", "model", "download",
                "--model_id", base_model.get("ais_model_id", ""),
                "--version_id", version_id,
                "--output_path", "/home/work/base_model",
                "--project", exp_config.get("data").get("ais_project_id", ""),
            ],
            check=True,
        )

        # 训练
        run_training(yaml_path)

        # 获取output_dir
        output_dir = Path(exp_config.get("data").get("output_model_path"))

        # 拷贝 tensorboard/logging_dir 到 output_dir
        try:
            with open(yaml_path) as f:
                yaml_cfg = yaml.safe_load(f)
            logging_dir = yaml_cfg.get("logging_dir", "") if yaml_cfg else ""
            if logging_dir:
                tb_src = Path(logging_dir)
                if tb_src.exists():
                    tb_dest = output_dir / "tensorboard"
                    shutil.copytree(tb_src, tb_dest, dirs_exist_ok=True)
                    log.info("Tensorboard copied to %s", tb_dest)
        except Exception as e:
            log.warning("Failed to copy tensorboard: %s", e)

        # 拷贝/home/work/log 到output_dir
        try:
            log_src = Path("/home/work/log")
            if log_src.exists():
                log_dest = output_dir / "log"
                shutil.copytree(log_src, log_dest, dirs_exist_ok=True)
                log.info("Training logs copied to %s", log_dest)
        except Exception as e:
            log.warning("Failed to copy training logs: %s", e)

        # 将 yaml 配置文件保存到 llm_auto_verification 共享存储，便于追溯
        output_dir.mkdir(parents=True, exist_ok=True)
        yaml_dest = output_dir / yaml_path.name
        shutil.copy2(yaml_path, yaml_dest)
        log.info("YAML config saved to %s", yaml_dest)

        # 只有 rank 0 负责上传产物和更新实验状态
        rank = int(os.environ.get("RANK", "0"))
        if rank != 0:
            log.info("Rank %d: skip upload and update, exiting.", rank)
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / output_dir.name
            shutil.copytree(
                output_dir, tmp_path,
                ignore=shutil.ignore_patterns("checkpoint*"),
            )
            upload_resp = upload_model_to_ais(
                model_id=base_model.get("ais_model_id", ""),
                project=exp_config.get("data").get("ais_project_id", ""),
                version_name=output_dir.name,
                file_path=str(tmp_path),
            )

        # 上传 checkpoint（如果启用）
        checkpoint_versions: list[dict[str, Any]] = []
        upload_checkpoints_flag = exp_config.get("data", {}).get("upload_checkpoints", False)
        if upload_checkpoints_flag:
            ckpt_dirs = sorted(output_dir.glob("checkpoint-*"))
            if not ckpt_dirs:
                log.warning("upload_checkpoints=True but no checkpoint-* dirs found in %s", output_dir)
            for ckpt_dir in ckpt_dirs:
                ckpt_version_name = f"{output_dir.name}-{ckpt_dir.name}"
                log.info("Uploading checkpoint %s as version %s", ckpt_dir, ckpt_version_name)
                ckpt_resp = upload_model_to_ais(
                    model_id=base_model.get("ais_model_id", ""),
                    project=exp_config.get("data").get("ais_project_id", ""),
                    version_name=ckpt_version_name,
                    file_path=str(ckpt_dir),
                )
                try:
                    step = int(ckpt_dir.name.split("-")[-1])
                except ValueError:
                    step = 0
                checkpoint_versions.append({
                    "ais_model_id": base_model.get("ais_model_id", ""),
                    "ais_model_version": ckpt_resp.get("version_id", ""),
                    "checkpoint_step": step,
                })

        # 更新实验（含最终模型和所有 checkpoint）
        update_exp(
            run_id,
            exp_id,
            model_id=base_model.get("ais_model_id", ""),
            version_id=upload_resp.get("version_id", ""),
            config_path=str(find_model_config(output_dir, yaml_path)),
            checkpoint_versions=checkpoint_versions if checkpoint_versions else None,
        )
    except Exception as e:
        log.error("Training pipeline failed: %s", e)
        try:
            update_experiment_run(exp_id=exp_id, run_id=run_id, request={
                "ais_experiment_id": exp_id,
                "ais_experiment_run_id": run_id,
                "status": 3,
                "completed_at": int(time.time()),
            })
        except Exception as update_err:
            log.error("Failed to report failure status to server: %s", update_err)
        raise

if __name__ == "__main__":
    main()