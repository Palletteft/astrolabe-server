-- compass_admin_activity_digests: 新增 user_notes 字段
ALTER TABLE `compass_admin_activity_digests`
  ADD COLUMN `user_notes` TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci DEFAULT NULL
  COMMENT 'User-appended notes'
  AFTER `error_message`;
