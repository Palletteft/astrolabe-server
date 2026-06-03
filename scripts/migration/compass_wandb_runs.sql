-- Minimal W&B-compatible run storage for Compass experiment tracking.

CREATE TABLE IF NOT EXISTS `compass_wandb_runs` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT,
  `entity` varchar(128) COLLATE utf8mb4_general_ci NOT NULL,
  `project` varchar(128) COLLATE utf8mb4_general_ci NOT NULL,
  `run_name` varchar(128) COLLATE utf8mb4_general_ci NOT NULL,
  `display_name` varchar(256) COLLATE utf8mb4_general_ci DEFAULT NULL,
  `description` longtext COLLATE utf8mb4_general_ci,
  `notes` longtext COLLATE utf8mb4_general_ci,
  `config_json` longtext COLLATE utf8mb4_general_ci,
  `summary_json` longtext COLLATE utf8mb4_general_ci,
  `sweep_name` varchar(256) COLLATE utf8mb4_general_ci DEFAULT NULL,
  `state` varchar(64) COLLATE utf8mb4_general_ci DEFAULT NULL,
  `tags_json` longtext COLLATE utf8mb4_general_ci,
  `uploaded_files_json` longtext COLLATE utf8mb4_general_ci,
  `history_line_count` int NOT NULL DEFAULT '0',
  `events_line_count` int NOT NULL DEFAULT '0',
  `log_line_count` int NOT NULL DEFAULT '0',
  `complete` tinyint(1) NOT NULL DEFAULT '0',
  `exit_code` int DEFAULT NULL,
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_wandb_run_identity` (`entity`, `project`, `run_name`),
  KEY `idx_wandb_project_updated` (`entity`, `project`, `updated_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Compass W&B MVP runs';

CREATE TABLE IF NOT EXISTS `compass_wandb_run_files` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT,
  `run_id` bigint unsigned NOT NULL,
  `file_name` varchar(512) COLLATE utf8mb4_general_ci NOT NULL,
  `content` longtext COLLATE utf8mb4_general_ci,
  `line_count` int NOT NULL DEFAULT '0',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_wandb_run_file` (`run_id`, `file_name`),
  KEY `idx_wandb_run_file_run_id` (`run_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Compass W&B MVP run files';

CREATE TABLE IF NOT EXISTS `compass_wandb_run_metrics` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT,
  `run_id` bigint unsigned NOT NULL,
  `row_index` bigint unsigned NOT NULL COMMENT 'Line offset in wandb-history.jsonl',
  `step` bigint DEFAULT NULL COMMENT 'W&B _step value',
  `metric_name` varchar(512) COLLATE utf8mb4_general_ci NOT NULL,
  `metric_value` double DEFAULT NULL COMMENT 'Numeric value for charting; NULL for non-numeric metrics',
  `metric_json` longtext COLLATE utf8mb4_general_ci COMMENT 'Original metric value as JSON',
  `logged_at` double DEFAULT NULL COMMENT 'W&B _timestamp value',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_wandb_metric_row_name` (`run_id`, `row_index`, `metric_name`),
  KEY `idx_wandb_metric_run_name_step` (`run_id`, `metric_name`, `step`),
  KEY `idx_wandb_metric_run_step` (`run_id`, `step`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Compass W&B normalized run metrics';
