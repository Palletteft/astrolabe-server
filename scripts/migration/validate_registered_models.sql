-- Validation queries for registered model rollout / backfill.

SELECT COUNT(*) AS missing_registered_model_count
FROM `compass_model_versions`
WHERE `registered_model_id` = 0;

SELECT COUNT(*) AS orphan_registered_model_count
FROM `compass_registered_models` rm
LEFT JOIN `compass_model_versions` mv
  ON mv.`registered_model_id` = rm.`id`
WHERE mv.`id` IS NULL;

SELECT
  mv.`id` AS model_version_id,
  mv.`model_name`,
  mv.`registered_model_id`,
  rm.`name` AS registered_model_name,
  JSON_UNQUOTE(JSON_EXTRACT(rm.`metadata`, '$.backfill_model_version_id')) AS backfill_model_version_id
FROM `compass_model_versions` mv
JOIN `compass_registered_models` rm
  ON rm.`id` = mv.`registered_model_id`
ORDER BY mv.`id` DESC
LIMIT 20;
