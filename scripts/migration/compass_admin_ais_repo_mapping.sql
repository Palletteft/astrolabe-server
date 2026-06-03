-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_admin_ais_repo_mapping
CREATE TABLE IF NOT EXISTS `compass_admin_ais_repo_mapping` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; compass_admin_ais_repo_mapping.id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Data platform repository ID; references dataset_repos.id',
  `ais_project_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'AIS project ID',
  `ais_dataset_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'AIS dataset ID',
  `datasource_path` varchar(2048) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS dataset datasource path, e.g. hdfs://...; empty when N/A',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Row creation time',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_repo_ais_project` (`repo_id`,`ais_project_id`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_ais_project_id` (`ais_project_id`),
  KEY `idx_ais_dataset_id` (`ais_dataset_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Data platform repo to AIS dataset mapping (one-to-many)';
