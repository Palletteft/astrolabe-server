-- compass_registered_models
CREATE TABLE IF NOT EXISTS `compass_registered_models` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'registered model primary key',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS project id',
  `model_repo_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'compass_model_repos.id',
  `name` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'stable logical model name for display and grouping',
  `source_experiment_run_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'experiment run that produced this registered model, 0 if not from experiment',
  `base_model_version_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'base model version used to produce this registered model, 0 if none',
  `checkpoint_step` int NOT NULL DEFAULT '0' COMMENT '0 means final model; >0 means intermediate checkpoint',
  `created_by` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'creator',
  `metadata` json DEFAULT NULL COMMENT 'reserved for future extensions',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_registered_model_identity` (`ais_project_id`, `model_repo_id`, `name`, `source_experiment_run_id`, `base_model_version_id`, `checkpoint_step`),
  KEY `idx_model_repo_id` (`model_repo_id`),
  KEY `idx_source_experiment_run_id` (`source_experiment_run_id`),
  KEY `idx_base_model_version_id` (`base_model_version_id`),
  KEY `idx_checkpoint_step` (`checkpoint_step`),
  KEY `idx_project_repo_name` (`ais_project_id`, `model_repo_id`, `name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='logical registered models';
