ALTER TABLE `compass_registered_models`
ADD COLUMN `checkpoint_step` int NOT NULL DEFAULT '0'
COMMENT '0 means final model; >0 means intermediate checkpoint'
AFTER `base_model_version_id`;

ALTER TABLE `compass_registered_models`
DROP INDEX `uk_registered_model_identity`;

ALTER TABLE `compass_registered_models`
ADD UNIQUE KEY `uk_registered_model_identity` (
  `ais_project_id`,
  `model_repo_id`,
  `name`,
  `source_experiment_run_id`,
  `base_model_version_id`,
  `checkpoint_step`
);

ALTER TABLE `compass_registered_models`
ADD KEY `idx_checkpoint_step` (`checkpoint_step`);
