-- Optional one-time DDL for databases that still use the legacy column name `description`
-- on these tables. Current ORM and scripts/migration fragments expect:
--   dataset_repos.repo_description
--   compass_admin_scheduled_task.task_description
--
-- Before running, inspect:
--   SHOW COLUMNS FROM dataset_repos;
--   SHOW COLUMNS FROM compass_admin_scheduled_task;
--
-- Skip any statement below if the target column already exists or the source column is absent.

ALTER TABLE `dataset_repos`
  CHANGE COLUMN `description` `repo_description` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL
  COMMENT 'Repository description (column renamed from reserved word description)';

ALTER TABLE `compass_admin_scheduled_task`
  CHANGE COLUMN `description` `task_description` text COLLATE utf8mb4_general_ci NULL DEFAULT NULL
  COMMENT 'Human-readable description (nullable TEXT)';
