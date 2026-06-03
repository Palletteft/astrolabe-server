-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_frameworks
CREATE TABLE IF NOT EXISTS `compass_frameworks` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `display_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Display name',
  `version` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Version string, e.g. v1/v2',
  `framework_type` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Framework task type: SFT / CPT / RL',
  `framework_usage` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Usage: Training / Inference',
  `framework_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Framework name, e.g. llama_factory',
  `git` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Git repository URL',
  `image_url` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Framework image URL',
  `commit_id` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Git commit id used to build the base image',
  `entry_point` varchar(4096) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Base image entrypoint',
  `owner_account` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Owner account',
  `ais_image_id` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS platform image ID',
  `ais_image_tag` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS platform image tag',
  `ais_project_id` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS project ID',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT 'Created at',
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT 'Last updated at',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_framework_version` (`framework_name`,`version`),
  KEY `idx_owner` (`owner_account`),
  KEY `idx_usage_framework` (`framework_usage`,`framework_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Framework image catalog';
