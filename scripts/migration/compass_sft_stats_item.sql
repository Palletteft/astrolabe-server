-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

CREATE TABLE IF NOT EXISTS `compass_sft_stats_item` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `repo_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Dataset repository ID (dataset_repos.id)',
  `namespace` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Repository namespace',
  `repo_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Repository name',
  `version_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Version PK (dataset_versions_tb.id)',
  `version_seq` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Version sequence or tag',
  `config_name` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'default' COMMENT 'Config name (matches sft_stats_report key)',
  `split_name` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'default' COMMENT 'Data split name',
  `item_status` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'pending' COMMENT 'Sub-task status: pending / running / success / failed',
  `error_message` text COLLATE utf8mb4_general_ci COMMENT 'Error detail on failure',
  `last_attempt_at` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last attempt time (Unix sec); 0 if never attempted',
  `duration_ms` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last run duration in ms; 0 if no record',
  `retry_count` int unsigned NOT NULL DEFAULT '0' COMMENT 'Retry count',
  `paused` tinyint NOT NULL DEFAULT '0' COMMENT '1=paused backfill until cleared',
  `ctime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Created at (Unix sec)',
  `mtime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last updated at (Unix sec)',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_version_config_split` (`version_id`,`config_name`,`split_name`),
  KEY `idx_item_status` (`item_status`),
  KEY `idx_repo` (`repo_id`),
  KEY `idx_paused` (`paused`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='SFT stats progress per config/split sub-task';
