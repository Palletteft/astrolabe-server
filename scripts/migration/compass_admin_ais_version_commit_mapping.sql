-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_admin_ais_version_commit_mapping
CREATE TABLE IF NOT EXISTS `compass_admin_ais_version_commit_mapping` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; compass_admin_ais_version_commit_mapping.id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Data platform repository ID',
  `version_seq` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Data platform version number',
  `ais_dataset_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'AIS dataset ID; dedup and lineage',
  `ais_repo_mapping_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'References compass_admin_ais_repo_mapping.id',
  `ais_commit_id` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS commit ID; data.id from AIS API POST /v1/dataset/commit; empty until committed',
  `commit_path` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'datasetDir passed when creating commit',
  `commit_message` text COLLATE utf8mb4_general_ci COMMENT 'description passed when creating commit; from version table commit_message',
  `ais_sync_status` varchar(50) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'pending' COMMENT 'Sync task status: pending/running/success/failed/skipped',
  `ais_sync_error_message` text COLLATE utf8mb4_general_ci COMMENT 'Error message when sync fails',
  `ais_sync_progress` int NOT NULL DEFAULT 0 COMMENT 'Sync progress 0-100 from GET /dataset/commit/detail',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Row creation time',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_repo_version_ais_dataset` (`repo_id`,`version_seq`,`ais_dataset_id`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_ais_dataset_id` (`ais_dataset_id`),
  KEY `idx_ais_repo_mapping_id` (`ais_repo_mapping_id`),
  KEY `idx_version_seq` (`version_seq`),
  KEY `idx_ais_sync_status` (`ais_sync_status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Data platform version to AIS commit mapping';
