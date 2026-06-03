-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_experiment_runs
CREATE TABLE IF NOT EXISTS `compass_experiment_runs` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Auto-increment primary key for experiment (used for internal association)',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Project ID from external AIS platform (core docking field)',
  `ais_experiment_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment ID from external AIS platform (core docking field)',
  `ais_experiment_run_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Run ID from external AIS platform (core docking field)',
  `experiment_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Experiment ID',
  `entrypoint_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Entrypoint ID',
  `experiment_run_name` varchar(256) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'run name',
  `run_description` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment run description',
  `base_model_snapshot` text COLLATE utf8mb4_general_ci COMMENT 'Base model snapshot at creation (JSON)',
  `output_model_snapshot` text COLLATE utf8mb4_general_ci COMMENT 'Output model snapshot at creation (JSON)',
  `dataset_list` text COLLATE utf8mb4_general_ci COMMENT 'List of dataset',
  `training_config_list` text COLLATE utf8mb4_general_ci COMMENT 'List of configs, include ,sh, .yaml',
  `creator` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Experiment run executor',
  `experiment_run_status` int NOT NULL DEFAULT '0' COMMENT 'Experiment run status: -2: dispatching, -1: queued, 0: waiting, 1: running, 2: completed, 3: failed, 4: stopped',
  `completed_at` datetime NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Experiment completion time (synced from AIS); epoch sentinel if not completed (DATETIME avoids TIMESTAMP default issues)',
  `created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Record creation time',
  `started_at` datetime NOT NULL DEFAULT '1970-01-01 00:00:00' COMMENT 'Experiment start time (synced from AIS); epoch sentinel if not started (DATETIME avoids TIMESTAMP default issues)',
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Record last update time',
  `experiment_run_metadata` text COLLATE utf8mb4_general_ci COMMENT 'Experiment run meta data, including image url, suit, instances, shm, filesystem, etc.',
  `failure_analysis` mediumtext COLLATE utf8mb4_general_ci COMMENT 'JSON: failure analysis status, summary, and per-pod results',
  `gpu_allocation_detail` text COLLATE utf8mb4_general_ci COMMENT 'GPU 分配明细 JSON: [{"quota_id":1,"quota_type":"dedicated","team_name":"SFT","gpu_count":8}]',
  `priority` int NOT NULL DEFAULT '0' COMMENT '排队优先级 1-10, higher=more urgent, 0=未设置/历史兼容',
  `queued_at` timestamp NULL DEFAULT NULL COMMENT '入队时间（作为历史记录保留）',
  `team_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'team id',
  PRIMARY KEY (`id`),
  KEY `idx_owner` (`creator`),
  KEY `idx_completed_at` (`completed_at`),
  KEY `idx_queue_dispatch` (`experiment_run_status`,`priority`,`queued_at`),
  KEY `idx_resource_team_active` (`ais_project_id`,`team_id`,`experiment_run_status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Experiment run table';
