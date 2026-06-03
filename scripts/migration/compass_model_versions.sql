-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_model_versions
CREATE TABLE IF NOT EXISTS `compass_model_versions` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Auto-increment primary key for model (used for internal association)',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
  `ais_model_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model ID from external AIS platform (core docking field)',
  `ais_model_version` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model version from external AIS platform (core docking field)',
  `model_repo_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Model repo ID',
  `registered_model_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'logical registered model id',
  `base_model_version_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'base model id',
  `experiment_run_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Experiment run ID from external AIS platform (core docking field)',
  `model_name` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model name',
  `model_version` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model version',
  `model_path` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model path of the model',
  `model_format` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'huggingface' COMMENT 'Model format: huggingface / megatron',
  `checkpoint_step` int NOT NULL DEFAULT '0' COMMENT 'Checkpoint step',
  `creator` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model owner',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
  `model_config` json DEFAULT NULL COMMENT 'model config',
  `model_ip` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model IP (inference endpoint)',
  `inference_status` int NOT NULL DEFAULT '-1' COMMENT 'Inference status: -1=not started, 0=waiting, 1=running, 2=failed, 3=stopped',
  `inference_experiment_run_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'model inference service experiment ID (internal; 0 if none)',
  `ais_inference_exp_run_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS inference experiment run ID',
  PRIMARY KEY (`id`),
  KEY `idx_name` (`model_name`),
  KEY `idx_owner` (`creator`),
  KEY `idx_created_at` (`created_at`),
  KEY `idx_registered_model_id` (`registered_model_id`),
  KEY `idx_base_model_version_id` (`base_model_version_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Model table';
