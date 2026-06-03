-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_admin_scheduled_task
CREATE TABLE IF NOT EXISTS `compass_admin_scheduled_task` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `task_name` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Unique task identifier',
  `task_type` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'general' COMMENT 'Category: data_sync, cleanup, report, etc.',
  `task_description` text COLLATE utf8mb4_general_ci COMMENT 'Human-readable description (nullable TEXT)',
  `task_function` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Registered function key, e.g. example.hello_world',
  `schedule_type` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'interval' COMMENT 'interval, cron, or once',
  `schedule_value` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '300' COMMENT 'Interval seconds, cron expression, or ignored for once',
  `task_payload` json DEFAULT NULL COMMENT 'Optional JSON payload passed to task function',
  `enabled` tinyint NOT NULL DEFAULT '1' COMMENT 'Whether enabled: 0/1',
  `timeout_seconds` int unsigned NOT NULL DEFAULT '90' COMMENT 'Run timeout in seconds',
  `max_retries` int unsigned NOT NULL DEFAULT '0' COMMENT 'Maximum retries',
  `last_run_at` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last run start (Unix sec); 0 if never started',
  `last_run_status` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Last run status: empty/running/success/failed, etc.',
  `last_run_duration_ms` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last run duration in milliseconds',
  `last_error` text COLLATE utf8mb4_general_ci COMMENT 'Error message from last failure',
  `next_run_at` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Next scheduled time (Unix sec); 0 if not scheduled',
  `executor_node` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Hostname/node that last claimed this task',
  `env_tag` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Environment tag; empty = any executor',
  `created_by` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Creator username',
  `ctime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Created at (Unix sec)',
  `mtime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Updated at (Unix sec)',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_task_name` (`task_name`),
  KEY `idx_enabled_next_run` (`enabled`,`next_run_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Scheduled task definitions for admin scheduler';
