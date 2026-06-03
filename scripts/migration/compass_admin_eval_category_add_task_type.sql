ALTER TABLE compass_admin_eval_category
    ADD COLUMN task_type VARCHAR(32) DEFAULT NULL COMMENT '任务类型：agent 或 harness' AFTER sheet_list,
    ADD COLUMN requires_aenv TINYINT DEFAULT 0 COMMENT '是否需要调度 aenv 环境，0=否 1=是' AFTER task_type,
    ADD COLUMN agent_config TEXT DEFAULT NULL COMMENT 'agent 配置 JSON' AFTER requires_aenv;
