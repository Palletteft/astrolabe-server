-- Rollout schema for registered-model based model version grouping.
-- Execute from repo root, for example:
--   mysql < scripts/migration/rollout_registered_models.sql

SOURCE scripts/migration/compass_registered_models.sql;
SOURCE scripts/migration/patch_compass_registered_models_add_checkpoint_step.sql;
SOURCE scripts/migration/patch_compass_model_versions_add_model_format.sql;
SOURCE scripts/migration/patch_compass_model_versions_add_registered_model.sql;
SOURCE scripts/migration/patch_model_registration_tasks_add_registered_model.sql;
