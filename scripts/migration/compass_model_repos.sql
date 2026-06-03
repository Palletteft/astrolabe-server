-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_model_repos
CREATE TABLE IF NOT EXISTS `compass_model_repos` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Auto-increment primary key for experiment run config (used for internal association)',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
  `ais_model_repo_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model repo ID from external AIS platform (core docking field)',
  `model_repo_name` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model repo name',
  `model_repo_description` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model repo description',
  `metadata` text DEFAULT NULL COMMENT 'Model repo metadata (JSON string), stores megatron_model_type etc.',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Experiment run config table';
