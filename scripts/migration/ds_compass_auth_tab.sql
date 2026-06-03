-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- ds_compass_auth_tab
CREATE TABLE IF NOT EXISTS `ds_compass_auth_tab` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'auto id',
  `requestor` varchar(64) NOT NULL DEFAULT '' COMMENT 'create email address',
  `updater` varchar(64) NOT NULL DEFAULT '' COMMENT 'updater email address',
  `display_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Display label for API key',
  `status_flag` varchar(64) NOT NULL DEFAULT '' COMMENT 'status',
  `api_key` varchar(512) NOT NULL DEFAULT '' COMMENT 'api key',
  `dataset_role` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'full' COMMENT 'Dataset permission: full=full access; eval=evaluation only (first 10 rows, download disabled)',
  `ais_project_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'AIS project ID specified when creating token',
  `ctime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'create time',
  `mtime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'modify time',
  `last_used_at` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'last used at (unix timestamp); 0 if never',
  `employee_code` varchar(100) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Employee ID',
  PRIMARY KEY (`id`),
  KEY `idx_requestor` (`requestor`,`id`),
  KEY `idx_ak_status` (`api_key`(191),`status_flag`),
  KEY `idx_requestor_status_id` (`requestor`,`status_flag`,`id` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
