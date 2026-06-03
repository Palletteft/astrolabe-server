-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.
-- Upgrading an older DB that lacks `is_deleted`: run patch_compass_ais_project_is_deleted.sql

-- compass_ais_project
CREATE TABLE IF NOT EXISTS `compass_ais_project` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; compass_ais_project.id',
  `project_display_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'AIS project display name in Compass (slug source for namespace; column renamed from reserved word name)',
  `ais_project_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'AIS platform project ID',
  `ais_suit_list` json NULL DEFAULT NULL COMMENT 'AIS suit list (JSON)',
  `filesystem_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Filesystem ID; 0 when unset',
  `model_filesystem_name` varchar(255) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Model filesystem name; empty when unset',
  `is_deleted` tinyint(1) NOT NULL DEFAULT 0 COMMENT 'Soft delete flag; 1=removed from active use',
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='AIS projects allowed for Compass sync and token binding';
