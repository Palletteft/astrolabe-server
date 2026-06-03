-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_experiments
CREATE TABLE IF NOT EXISTS `compass_experiments` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Auto-increment primary key for experiment (used for internal association)',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
  `ais_experiment_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment ID from external AIS platform (core docking field)',
  `experiment_name` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment name',
  `experiment_description` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment description',
  `creator` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment owner',
  `file_system_id_list` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Default file system id, separated by comma',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_ais_experiment_id` (`ais_experiment_id`),
  KEY `idx_owner` (`creator`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Experiment table';
