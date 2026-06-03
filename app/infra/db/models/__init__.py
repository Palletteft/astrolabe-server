"""数据模型层（SQLModel模型）"""
# 导入所有模型，以便在init_db时注册
from app.infra.db.models.auth import Auth
from app.infra.db.models.user import User
# 新表设计模型（根据最新数据库表设计文档）
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_repo_download_event import DatasetRepoDownloadEvent
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.data_file import DataFile
from app.infra.db.models.version_upload_task import VersionUploadTask
from app.infra.db.models.file_upload_task import FileUploadTask
from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.infra.db.models.compass_admin_ais_version_commit_mapping import DsAisVersionCommitMapping
from app.infra.db.models.compass_ais_project import CompassAisProject
from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota
# 实验相关模型
from app.infra.db.models.experiment import Experiment
from app.infra.db.models.model_repo import ModelRepo
from app.infra.db.models.registered_model import RegisteredModel
from app.infra.db.models.experiment_run import ExperimentRun
from app.infra.db.models.model_version import ModelVersion
from app.infra.db.models.wandb_run import WandbRun, WandbRunFile, WandbRunMetric
# 评测任务
from app.infra.db.models.evaluate_task import EvaluateTask
# 评测分类
from app.infra.db.models.eval_category import EvalCategory
# 数据质量评估
from app.infra.db.models.dq_prompt_version import DqPromptVersion
from app.infra.db.models.dq_eval_task import DqEvalTask
# 文档互动
from app.infra.db.models.document_interaction import DocumentComment, DocumentLike, DocumentBookmark
# Hive 同步任务
from app.infra.db.models.hive_sync_task import HiveSyncTask

__all__ = [
    "Auth",
    "User",
    # 新表设计模型
    "DatasetRepo",
    "DatasetRepoDownloadEvent",
    "DatasetVersionTb",
    "DataFile",
    "VersionUploadTask",
    "FileUploadTask",
    "DsAisRepoMapping",
    "DsAisVersionCommitMapping",
    "CompassAisProject",
    "CompassTeam",
    "CompassTeamQuota",
    # 实验相关模型
    "Experiment",
    "ModelRepo",
    "RegisteredModel",
    "ExperimentRun",
    "ModelVersion",
    "WandbRun",
    "WandbRunFile",
    "WandbRunMetric",
    # 评测任务
    "EvaluateTask",
    # 评测分类
    "EvalCategory",
    # 数据质量评估
    "DqPromptVersion",
    "DqEvalTask",
    # 文档互动
    "DocumentComment",
    "DocumentLike",
    "DocumentBookmark",
    # Hive 同步任务
    "HiveSyncTask",
]
