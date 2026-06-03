-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- compass_admin_user: admin users; replaces dataset whitelist compass_datasets_white_list from the legacy config center
CREATE TABLE IF NOT EXISTS `compass_admin_user` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key, auto-increment ID',
  `user_name` varchar(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Unique username used as login identifier',
  `email` varchar(128) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Unique email address',
  `user_role` varchar(16) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'AE' COMMENT 'Role: admin, BE (backend), AE (app engineer), TE (test engineer)',
  `account_status` varchar(16) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'active' COMMENT 'Status: active or inactive',
  `last_login_at` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Last login time (Unix timestamp, seconds); 0 if never logged in',
  `ctime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Created at (Unix timestamp, seconds)',
  `mtime` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'Updated at (Unix timestamp, seconds)',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_user_name` (`user_name`),
  UNIQUE KEY `uniq_email` (`email`),
  KEY `idx_user_role` (`user_role`),
  KEY `idx_user_status` (`account_status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Admin user table (replaces config-center whitelist)';
