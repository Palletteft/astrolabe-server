
# Experiment 表设计

```mermaid
erDiagram
    experiments {}

    model_repos {}

    entrypoints {}

    experiment_runs {
        BIGINT id PK
        VARCHAR ais_project_id
        VARCHAR ais_experiment_id
        VARCHAR ais_experiment_run_id
        BIGINT experiment_id
        BIGINT entrypoint_id
    }

    models {
        BIGINT id PK
        VARCHAR ais_project_id
        VARCHAR ais_model_id
        VARCHAR ais_model_version
        BIGINT model_repo_id
        BIGINT experiment_run_id
        BIGINT base_model_version_id
    }

    experiments ||--o{ experiment_runs : "experiment_id（逻辑关联）"
    entrypoints ||--o{ experiment_runs : "entrypoint_id（逻辑关联）"
    experiment_runs ||--o{ models : "experiment_run_id（逻辑关联）"
    model_repos ||--o{ models : "model_repo_id（逻辑关联）"
    models ||--o{ models : "base_model_version_id（基础模型，自引用逻辑关联）"
```

```sql
-- 录入实验，可改成配置中心管理
CREATE TABLE compass_experiments (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'Auto-increment primary key for experiment (used for internal association)',
    ais_project_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
    ais_experiment_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Experiment ID from external AIS platform (core docking field)',
    experiment_name VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Experiment name',
    experiment_description VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Experiment description',
    creator VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Experiment owner',
    file_system_id_list VARCHAR(256) NOT NULL DEFAULT '' COMMENT 'Default file system id, separated by comma',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
    UNIQUE KEY uniq_ais_experiment_id (ais_experiment_id),
    INDEX idx_owner (creator)
) COMMENT 'Experiment table';

-- 录入模型仓库，可改成配置中心管理
CREATE TABLE compass_model_repos (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'Auto-increment primary key for experiment run config (used for internal association)',
    ais_project_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
    ais_model_repo_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Model repo ID from external AIS platform (core docking field)',
    model_repo_name VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Model repo name',
    model_repo_description VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Model repo description',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time'
) COMMENT 'Experiment run config table';

-- 录入entrypoint脚本，可改成配置中心管理
CREATE TABLE compass_experiment_entrypoints (
    id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT 'Auto-increment primary key for endpoint (used for internal association)',
    entrypoints_name VARCHAR(1024) NOT NULL COMMENT 'Endpoint name',
    entrypoints_description VARCHAR(1024) NOT NULL COMMENT 'Endpoint description',
    training_framework VARCHAR(256) NOT NULL COMMENT 'Training framework (e.g., Llama-Factory, etc.)',
    task_type VARCHAR(256) NOT NULL COMMENT 'Training task type (e.g., SFT, RL, etc.), combine with framework to get entry point',
    entrypoint_version VARCHAR(256) NOT NULL COMMENT 'Version',
    entrypoint_content TEXT NULL COMMENT 'Entrypoint content',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
) COMMENT 'entrypoints table';

CREATE TABLE compass_experiment_runs (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'Auto-increment primary key for experiment (used for internal association)',
    ais_project_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
    ais_experiment_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Experiment ID from external AIS platform (core docking field)',
    ais_experiment_run_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Run ID from external AIS platform (core docking field)',
    experiment_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Experiment ID',
    entrypoint_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Entrypoint ID',
    experiment_run_name VARCHAR(256) NOT NULL DEFAULT '' COMMENT 'Experiment run name',
    run_description VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Experiment run description',
    base_model_snapshot TEXT COMMENT '创建时的基础模型快照（JSON）',
    output_model_snapshot TEXT COMMENT '创建时的产出模型快照（JSON）',
    dataset_list TEXT NULL COMMENT 'List of dataset',
    training_config_list TEXT NULL COMMENT 'List of configs, include ,sh, .yaml',
    creator VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Experiment run executor',
    experiment_run_status INT NOT NULL DEFAULT 0 COMMENT 'Experiment run status: 0: waiting, 1: running, 2: completed, 3: failed',
    completed_at TIMESTAMP NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Experiment completion time (synced from AIS); epoch sentinel if not completed',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
    started_at TIMESTAMP NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Experiment start time (synced from AIS); epoch sentinel if not started',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
    experiment_run_metadata TEXT COMMENT 'Experiment run meta data, including image url, suit, instances, shm, filesystem, etc.',
    INDEX idx_owner (creator),
    INDEX idx_completed_at (completed_at)
) COMMENT 'Experiment run table';

CREATE TABLE compass_model_versions (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'Auto-increment primary key for model (used for internal association)',
    ais_project_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
    ais_model_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Model ID from external AIS platform (core docking field)',
    ais_model_version VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Model version from external AIS platform (core docking field)',
    model_repo_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Model repo ID',
    base_model_version_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Base model version ID (self-referencing compass_model_versions.id)',
    experiment_run_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Experiment run ID from external AIS platform (core docking field)',
    model_name VARCHAR(256) NOT NULL DEFAULT '' COMMENT 'Model name',
    model_version VARCHAR(256) NOT NULL DEFAULT '' COMMENT 'Model version',
    model_path VARCHAR(1024) NOT NULL DEFAULT '' COMMENT 'Model path',
    checkpoint_step INT NOT NULL DEFAULT 0 COMMENT 'Checkpoint step',
    creator VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'Model owner',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
    model_config JSON NULL COMMENT 'model config',
    model_ip VARCHAR(256) NOT NULL DEFAULT '' COMMENT 'Model IP (inference endpoint)',
    inference_status INT NOT NULL DEFAULT -1 COMMENT '推理状态：-1=未启动推理，0=waiting，1=running，2=failed，3=stopped',
    inference_experiment_run_id BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT 'Internal inference experiment run id; 0 if none',
    ais_inference_exp_run_id VARCHAR(64) NOT NULL DEFAULT '' COMMENT 'AIS inference experiment run ID',
    INDEX idx_name (model_name),
    INDEX idx_owner (creator),
    INDEX idx_created_at (created_at),
    INDEX idx_base_model_version_id (base_model_version_id)
) COMMENT 'Model table';

-- 数据库迁移语句（从旧表迁移到新字段）
-- ALTER TABLE compass_model_versions ADD COLUMN base_model_version_id BIGINT NULL COMMENT 'Base model version ID (self-referencing compass_model_versions.id)' AFTER model_path;
-- ALTER TABLE compass_model_versions ADD INDEX idx_base_model_version_id (base_model_version_id);
-- 迁移完成后可删除旧表：DROP TABLE IF EXISTS compass_model_lineages;
```
