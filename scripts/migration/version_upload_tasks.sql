-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- version_upload_tasks
CREATE TABLE IF NOT EXISTS `version_upload_tasks` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; version_upload_tasks.id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Associated repository ID',
  `version_seq` varchar(100) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Version number',
  `branch` varchar(100) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'main' COMMENT 'Branch name',
  `task_status` varchar(50) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'pending' COMMENT 'Task status (column renamed from reserved word status)',
  `total_files` int NOT NULL DEFAULT 0 COMMENT 'Total file count',
  `completed_files` int NOT NULL DEFAULT 0 COMMENT 'Completed file count',
  `failed_files` int NOT NULL DEFAULT 0 COMMENT 'Failed file count',
  `error_message` text COLLATE utf8mb4_general_ci COMMENT 'Error message',
  `error_details` json NULL DEFAULT NULL COMMENT 'Detailed error info (JSON)',
  `commit_message` text COLLATE utf8mb4_general_ci COMMENT 'Version commit message',
  `client_version` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Client/SDK version when creating this version; written to dataset_versions_tb on upload completion',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Task creation time',
  `started_at` datetime(3) NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Task start time; epoch sentinel if not started (DATETIME(3): avoids TIMESTAMP default issues)',
  `completed_at` datetime(3) NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Task completion time; epoch sentinel if not completed (DATETIME(3): avoids TIMESTAMP default issues)',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  `created_by` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Creator identifier',
  PRIMARY KEY (`id`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_repo_version_seq` (`repo_id`,`version_seq`),
  KEY `idx_status` (`task_status`),
  KEY `idx_created_at` (`created_at` DESC),
  KEY `idx_status_created_at` (`task_status`,`created_at` DESC),
  KEY `idx_repo_created_at` (`repo_id`,`created_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Version upload tasks; overall upload state per version';
