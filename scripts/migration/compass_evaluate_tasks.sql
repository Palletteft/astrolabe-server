-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_evaluate_tasks (validator-friendly: utf8mb4_general_ci, NOT NULL + defaults, no reserved column name)
CREATE TABLE IF NOT EXISTS `compass_evaluate_tasks` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `model_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model name',
  `model_path` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model storage path or identifier',
  `task_list` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT 'Task list (JSON string); nullable TEXT',
  `sheet_name` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Sheet name; Google Sheet tab, filled on callback from model_type mapping',
  `model_type` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model type',
  `priority` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'Medium' COMMENT 'Priority: High / Medium / Low',
  `task_status` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Callback task status, e.g. success, fail, Waiting',
  `task_result` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT 'Callback evaluation result (JSON string)',
  `error_message` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT 'Error message when task fails',
  `remark` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Remark',
  `framework_id` int NOT NULL DEFAULT 0 COMMENT 'Framework ID; DB write only',
  `model_version_id` bigint NOT NULL DEFAULT 0 COMMENT 'Model version ID; DB write only',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
  `creator` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Creator',
  `evaluation_name` varchar(100) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Evaluation task display title (renamed from legacy column)',
  `completed_at` datetime NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Evaluation completion time; epoch sentinel until completed',
  `model_repo_id` bigint NOT NULL DEFAULT 0 COMMENT 'Model repo id',
  `task_detail_s3_url` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT 'Task detail payload URL or JSON on S3',
  `alias` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Task alias; unique with model_name for task identity',
  `model_config_json` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT 'Model base config JSON string',
  `grader_enabled` tinyint(1) NOT NULL DEFAULT 0 COMMENT 'Whether LLM-as-judge grader is enabled',
  `grader_model` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Grader model name',
  `grader_endpoint` varchar(512) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Grader inference host:port',
  `grader_prompt_id` bigint NOT NULL DEFAULT 0 COMMENT 'Grader prompt version id (compass_dq_prompt_versions.id)',
  PRIMARY KEY (`id`),
  KEY `idx_sheet_name` (`sheet_name`),
  KEY `idx_priority` (`priority`),
  KEY `idx_created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Evaluation task records';
