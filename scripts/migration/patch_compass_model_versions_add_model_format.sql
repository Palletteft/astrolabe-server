ALTER TABLE `compass_model_versions`
ADD COLUMN `model_format` varchar(32) COLLATE utf8mb4_general_ci NOT NULL DEFAULT 'huggingface'
COMMENT 'Model format: huggingface / megatron'
AFTER `model_path`;
