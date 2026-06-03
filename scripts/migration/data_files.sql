-- Schema fragment for astrolabe-server (MySQL).
-- Apply in dependency order if needed; see sibling files under scripts/migration/.

-- data_files
CREATE TABLE IF NOT EXISTS `data_files` (
  `id` bigint unsigned NOT NULL AUTO_INCREMENT COMMENT 'Primary key; data_files.id',
  `repo_id` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'Associated repository ID',
  `filename` varchar(1024) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'File name',
  `s3_path` varchar(2048) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Full S3 path',
  `content_hash` char(64) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'Blake3 hash of file content (deduplication)',
  `size_bytes` bigint unsigned NOT NULL DEFAULT 0 COMMENT 'File size in bytes',
  `file_type` varchar(50) COLLATE utf8mb4_general_ci NOT NULL DEFAULT '' COMMENT 'File type; empty string when unknown',
  `created_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT 'Time file was first created',
  `updated_at` timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3) COMMENT 'Last update time',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uniq_repo_content_hash` (`repo_id`,`content_hash`) COMMENT 'Deduplicate by repository + content hash',
  KEY `idx_repo_id` (`repo_id`),
  KEY `idx_filename` (`filename`(191)),
  KEY `idx_s3_path` (`s3_path`(191)),
  KEY `idx_file_type` (`file_type`),
  KEY `idx_created_at` (`created_at` DESC),
  KEY `idx_repo_created_at` (`repo_id`,`created_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='Data files table; file metadata for dedup and lookup';
