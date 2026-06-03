ALTER TABLE `model_registration_tasks`
ADD COLUMN `registered_model_id` bigint unsigned NULL COMMENT 'compass_registered_models.id'
AFTER `model_repo_id`;
