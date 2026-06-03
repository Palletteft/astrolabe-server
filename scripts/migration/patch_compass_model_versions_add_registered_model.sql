ALTER TABLE `compass_model_versions`
ADD COLUMN `registered_model_id` bigint unsigned NOT NULL DEFAULT '0' COMMENT 'logical registered model id'
AFTER `model_repo_id`;

ALTER TABLE `compass_model_versions`
ADD KEY `idx_registered_model_id` (`registered_model_id`);
