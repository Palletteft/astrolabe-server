-- Async experiment submission queue fields and scheduler registration.
-- This patch is idempotent for environments where the queue columns already exist.

ALTER TABLE `compass_experiment_runs`
  MODIFY COLUMN `experiment_run_status` int NOT NULL DEFAULT '0'
    COMMENT 'Experiment run status: -2=dispatching, -1=queued, 0=waiting, 1=running, 2=completed, 3=failed, 4=stopped';

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD COLUMN `gpu_allocation_detail` text COLLATE utf8mb4_general_ci COMMENT ''GPU 分配明细 JSON: [{"quota_id":1,"quota_type":"dedicated","team_name":"SFT","gpu_count":8}]''',
    'SELECT ''column gpu_allocation_detail already exists'''
  )
  FROM INFORMATION_SCHEMA.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND COLUMN_NAME = 'gpu_allocation_detail'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD COLUMN `priority` int NOT NULL DEFAULT ''0'' COMMENT ''排队优先级 1-10, higher=more urgent, 0=未设置/历史兼容''',
    'SELECT ''column priority already exists'''
  )
  FROM INFORMATION_SCHEMA.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND COLUMN_NAME = 'priority'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD COLUMN `queued_at` timestamp NULL DEFAULT NULL COMMENT ''入队时间（作为历史记录保留）''',
    'SELECT ''column queued_at already exists'''
  )
  FROM INFORMATION_SCHEMA.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND COLUMN_NAME = 'queued_at'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD COLUMN `team_id` bigint unsigned NOT NULL DEFAULT ''0'' COMMENT ''team id''',
    'SELECT ''column team_id already exists'''
  )
  FROM INFORMATION_SCHEMA.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND COLUMN_NAME = 'team_id'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD KEY `idx_queue_dispatch` (`experiment_run_status`,`priority`,`queued_at`)',
    'SELECT ''index idx_queue_dispatch already exists'''
  )
  FROM INFORMATION_SCHEMA.STATISTICS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND INDEX_NAME = 'idx_queue_dispatch'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := (
  SELECT IF(
    COUNT(*) = 0,
    'ALTER TABLE `compass_experiment_runs` ADD KEY `idx_resource_team_active` (`ais_project_id`,`team_id`,`experiment_run_status`)',
    'SELECT ''index idx_resource_team_active already exists'''
  )
  FROM INFORMATION_SCHEMA.STATISTICS
  WHERE TABLE_SCHEMA = DATABASE()
    AND TABLE_NAME = 'compass_experiment_runs'
    AND INDEX_NAME = 'idx_resource_team_active'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

INSERT INTO `compass_admin_scheduled_task`
  (`task_name`, `task_type`, `task_description`, `task_function`,
   `schedule_type`, `schedule_value`, `task_payload`,
   `enabled`, `timeout_seconds`, `max_retries`,
   `last_run_at`, `last_run_status`, `last_run_duration_ms`, `last_error`,
   `next_run_at`, `executor_node`, `env_tag`,
   `created_by`, `ctime`, `mtime`)
VALUES
  ('experiment_queue.dispatch', 'experiment_queue', '实验异步提交队列调度',
   'experiment_queue.dispatch',
   'interval', '300',
   '{"ais_project_id":"100476","max_submissions":10,"stale_timeout_seconds":150}',
   1, 300, 0,
   0, '', 0, NULL,
   UNIX_TIMESTAMP(), '', 'test',
   'system', UNIX_TIMESTAMP(), UNIX_TIMESTAMP())
ON DUPLICATE KEY UPDATE
  `task_type` = VALUES(`task_type`),
  `task_description` = VALUES(`task_description`),
  `task_function` = VALUES(`task_function`),
  `schedule_type` = VALUES(`schedule_type`),
  `schedule_value` = VALUES(`schedule_value`),
  `task_payload` = VALUES(`task_payload`),
  `enabled` = VALUES(`enabled`),
  `timeout_seconds` = VALUES(`timeout_seconds`),
  `max_retries` = VALUES(`max_retries`),
  `last_run_status` = '',
  `last_error` = NULL,
  `executor_node` = '',
  `env_tag` = VALUES(`env_tag`),
  `next_run_at` = UNIX_TIMESTAMP(),
  `mtime` = UNIX_TIMESTAMP();
