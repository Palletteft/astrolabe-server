-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- dataset_repo_download_events
CREATE TABLE IF NOT EXISTS `dataset_repo_download_events` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; download event id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'dataset_repos.id',
  `downloader` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'API token requestor; empty if unknown',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Event time',
  PRIMARY KEY (`id`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_repo_created` (`repo_id`,`created_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Dataset SDK read credential download events';
