-- One-time migration: compass_ais_project soft-delete support.
-- New installs already get `is_deleted` from compass_ais_project.sql (CREATE TABLE).
-- Use this file only on databases that were created before that column existed.
--
-- Before running:
--   SHOW COLUMNS FROM compass_ais_project LIKE 'is_deleted';
-- Skip the ALTER below if the column already exists.
--
-- Do not use AFTER … here: some online DDL / schema checks reject changing
-- column position; the column is appended at the end of the table, which is
-- equivalent for the application (SQLModel maps by name, not ordinal).

ALTER TABLE `compass_ais_project`
  ADD COLUMN `is_deleted` tinyint(1) NOT NULL DEFAULT 0
  COMMENT 'Soft delete flag; 1=removed from active use';

-- Optional data fix: soft-delete the AIS project whose Compass display name is exactly `LLM`
-- (does not match `LLM Auto`). Adjust the WHERE clause if your row uses a different name.
UPDATE `compass_ais_project`
SET `is_deleted` = 1
WHERE `project_display_name` = 'LLM';
