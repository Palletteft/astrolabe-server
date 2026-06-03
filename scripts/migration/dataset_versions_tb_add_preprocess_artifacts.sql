-- 一次性变更：为已有库增加预处理产物 JSON 列（与 ORM ``DatasetVersionTb.preprocess_artifacts`` 对齐）。
-- 若列已存在，执行会报错，可忽略或先检查 INFORMATION_SCHEMA。

ALTER TABLE `dataset_versions_tb`
  ADD COLUMN `preprocess_artifacts` json NULL DEFAULT NULL
  COMMENT 'Bin/idx preprocess metadata keyed by preset:config:split'
  AFTER `language_report`;
