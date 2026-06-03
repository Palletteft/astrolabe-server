-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- file_upload_tasks
CREATE TABLE IF NOT EXISTS `file_upload_tasks` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; file_upload_tasks.id',
  `version_task_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Associated version task ID',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Associated repository ID',
  `content_hash` char(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'File content hash',
  `filename` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'File name',
  `task_status` varchar(50) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'pending' COMMENT 'Task status (column renamed from reserved word status)',
  `size_bytes` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'File size in bytes',
  `uploaded_bytes` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Uploaded bytes',
  `s3_path` varchar(2048) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'S3 path; empty until uploaded or skipped with known path',
  `error_message` text COLLATE utf8mb4_general_ci COMMENT 'Error message',
  `error_details` json NULL DEFAULT NULL COMMENT 'Detailed error info (JSON)',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Task creation time',
  `started_at` datetime(3) NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Task start time; epoch sentinel if not started (DATETIME(3): avoids TIMESTAMP default issues)',
  `completed_at` datetime(3) NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Task completion time; epoch sentinel if not completed (DATETIME(3): avoids TIMESTAMP default issues)',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  PRIMARY KEY (`id`),
  KEY `idx_version_task_id` (`version_task_id`),
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_content_hash` (`content_hash`),
  KEY `idx_status` (`task_status`),
  KEY `idx_status_created_at` (`task_status`,`created_at` DESC),
  KEY `idx_version_task_created_at` (`version_task_id`,`created_at` DESC),
  KEY `idx_version_task_status` (`version_task_id`,`task_status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Per-file upload tasks';
