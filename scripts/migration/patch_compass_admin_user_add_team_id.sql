ALTER TABLE `compass_admin_user`
  ADD COLUMN `team_id` bigint unsigned NULL DEFAULT NULL COMMENT 'Team ID, references compass_admin_teams.id' AFTER `team`;

ALTER TABLE `compass_admin_user`
  ADD KEY `idx_team_id` (`team_id`);
