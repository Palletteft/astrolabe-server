-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- dataset_versions_tb
CREATE TABLE IF NOT EXISTS `dataset_versions_tb` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; dataset_versions_tb.id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Associated repository ID (dataset_repos.id)',
  `version_seq` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Version number',
  `branch` varchar(100) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'main' COMMENT 'Branch name',
  `all_configs` json NULL DEFAULT NULL COMMENT 'Full info for all configs, including features, splits, files',
  `current_config` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Name of the config currently in use',
  `metadata` json NULL DEFAULT NULL COMMENT 'Extra dataset metadata on the data asset portal',
  `data_verify_report` json NULL DEFAULT NULL COMMENT 'Per-config data verify report object map keyed by config name',
  `sft_stats_report` json NULL DEFAULT NULL COMMENT 'SFT stats report keyed by config:split',
  `language_report` json NULL DEFAULT NULL COMMENT 'Language detection report keyed by config:split',
  `preprocess_artifacts` json NULL DEFAULT NULL COMMENT 'Bin/idx preprocess metadata keyed by preset:config:split',
  `size_bytes` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Total data size in bytes',
  `commit_message` text COLLATE utf8mb4_general_ci COMMENT 'Version commit message',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Version creation time',
  `created_by` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Creator identifier',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  `parent_versions` text COLLATE utf8mb4_general_ci COMMENT 'Direct parent version info (JSON string)',
  `pipeline_s3_path` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Code snapshot S3 path s3://pipeline_code/{dataset_name}/{version}',
  `client_version` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Client/SDK version used when creating this version',
  `client_ip` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Client IP of upload request (including proxy X-Forwarded-For)',
  `user_agent` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'User-Agent of upload request',
  `schema_format` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Schema format for this version; inferred server-side from config.features',
  `file_format` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'On-disk or logical file format for this version (e.g. parquet)',
  `scene` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Dataset scene tags, comma-separated',
  `spec` json NULL DEFAULT NULL COMMENT 'HDFS dataset spec: path, source, snapshots, dict',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_repo_version_seq` (`repo_id`,`version_seq`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_branch` (`branch`),
  KEY `idx_version_seq` (`version_seq`),
  KEY `idx_created_at` (`created_at` DESC),
  KEY `idx_repo_created_id` (`repo_id`,`created_at` DESC,`id` DESC),
  KEY `idx_repo_branch_created_id` (`repo_id`,`branch`,`created_at` DESC,`id` DESC),
  KEY `idx_schema_format` (`schema_format`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Dataset version table; full metadata per version';

-- MySQL 8.0.13+ expression indexes omitted from CREATE TABLE for broad SQL parser compatibility.
-- ALTER TABLE `dataset_versions_tb` ADD KEY `idx_repo_current_cfg_created_id` (`repo_id`,(cast(`current_config` as char(255) charset utf8mb4)),`created_at` DESC,`id` DESC);
-- ALTER TABLE `dataset_versions_tb` ADD KEY `idx_current_config` ((cast(`current_config` as char(255) charset utf8mb4)));
-- ALTER TABLE `dataset_versions_tb` ADD KEY `idx_metadata_tags` ((cast(json_extract(`metadata`,_utf8mb4'$.tags') as char(255) charset utf8mb4)));
