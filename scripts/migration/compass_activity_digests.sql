-- compass_admin_activity_digests: 活动摘要表（日报 / 周报）
CREATE TABLE IF NOT EXISTS `compass_admin_activity_digests` (
  `id`              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `digest_type`     VARCHAR(16)  CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'daily'    COMMENT 'Digest type: daily or weekly',
  `scope_type`      VARCHAR(16)  CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'personal' COMMENT 'Scope type: personal or team',
  `scope_key`       VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL DEFAULT ''         COMMENT 'Scope identifier: user email for personal, team name for team',
  `date_from`       DATE         NOT NULL COMMENT 'Report start date (inclusive)',
  `date_to`         DATE         NOT NULL COMMENT 'Report end date (inclusive)',
  `structured_data` JSON                  DEFAULT NULL COMMENT 'Structured activity data (JSON)',
  `llm_summary`     TEXT         CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT 'LLM-generated natural language summary',
  `status`          VARCHAR(16)  CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'pending'  COMMENT 'Status: pending, generating, completed, failed',
  `error_message`   TEXT         CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT 'Error message on failure',
  `created_at`      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  INDEX `idx_scope`       (`scope_type`, `scope_key`),
  INDEX `idx_digest_type` (`digest_type`),
  INDEX `idx_date_range`  (`date_from`, `date_to`),
  INDEX `idx_status`      (`status`),
  INDEX `idx_created_at`  (`created_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- 日报定时任务（每天 20:00 UTC+8 = 12:00 UTC）
INSERT IGNORE INTO `compass_admin_scheduled_task`
  (`task_name`, `task_type`, `task_description`, `task_function`,
   `schedule_type`, `schedule_value`, `enabled`, `timeout_seconds`,
   `next_run_at`, `ctime`, `mtime`)
VALUES
  ('digest.daily', 'report', '每日个人活动摘要', 'digest.generate_daily',
   'cron', '0 20 * * *', 1, 600,
   0, UNIX_TIMESTAMP(), UNIX_TIMESTAMP());

-- 周报定时任务（每周五 20:00 UTC+8 = 12:00 UTC）
INSERT IGNORE INTO `compass_admin_scheduled_task`
  (`task_name`, `task_type`, `task_description`, `task_function`,
   `schedule_type`, `schedule_value`, `enabled`, `timeout_seconds`,
   `next_run_at`, `ctime`, `mtime`)
VALUES
  ('digest.weekly', 'report', '每周团队活动摘要', 'digest.generate_weekly',
   'cron', '0 20 * * 5', 1, 900,
   0, UNIX_TIMESTAMP(), UNIX_TIMESTAMP());
