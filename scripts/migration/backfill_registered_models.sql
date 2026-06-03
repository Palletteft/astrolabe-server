-- Backfill one registered model per historical model version.
-- Idempotent: each backfilled registered model stores source model_version.id
-- in metadata.backfill_model_version_id.

INSERT INTO `compass_registered_models` (
  `ais_project_id`,
  `model_repo_id`,
  `name`,
  `source_experiment_run_id`,
  `base_model_version_id`,
  `checkpoint_step`,
  `created_by`,
  `metadata`,
  `created_at`,
  `updated_at`
)
SELECT
  mv.`ais_project_id`,
  mv.`model_repo_id`,
  mv.`model_name`,
  COALESCE(mv.`experiment_run_id`, 0),
  COALESCE(mv.`base_model_version_id`, 0),
  COALESCE(mv.`checkpoint_step`, 0),
  MIN(mv.`creator`),
  JSON_OBJECT('backfill_source', 'compass_model_versions'),
  MIN(mv.`created_at`),
  MAX(mv.`updated_at`)
FROM `compass_model_versions` mv
WHERE mv.`registered_model_id` = 0
  AND NOT EXISTS (
    SELECT 1
    FROM `compass_registered_models` rm
    WHERE rm.`ais_project_id` = mv.`ais_project_id`
      AND rm.`model_repo_id` = mv.`model_repo_id`
      AND rm.`name` = mv.`model_name`
      AND rm.`source_experiment_run_id` = COALESCE(mv.`experiment_run_id`, 0)
      AND rm.`base_model_version_id` = COALESCE(mv.`base_model_version_id`, 0)
      AND rm.`checkpoint_step` = COALESCE(mv.`checkpoint_step`, 0)
  )
GROUP BY
  mv.`ais_project_id`,
  mv.`model_repo_id`,
  mv.`model_name`,
  COALESCE(mv.`experiment_run_id`, 0),
  COALESCE(mv.`base_model_version_id`, 0),
  COALESCE(mv.`checkpoint_step`, 0);

UPDATE `compass_model_versions` mv
JOIN `compass_registered_models` rm
  ON rm.`ais_project_id` = mv.`ais_project_id`
  AND rm.`model_repo_id` = mv.`model_repo_id`
  AND rm.`name` = mv.`model_name`
  AND rm.`source_experiment_run_id` = COALESCE(mv.`experiment_run_id`, 0)
  AND rm.`base_model_version_id` = COALESCE(mv.`base_model_version_id`, 0)
  AND rm.`checkpoint_step` = COALESCE(mv.`checkpoint_step`, 0)
SET mv.`registered_model_id` = rm.`id`
WHERE mv.`registered_model_id` = 0;
