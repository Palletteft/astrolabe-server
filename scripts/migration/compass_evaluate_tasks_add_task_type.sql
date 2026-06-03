ALTER TABLE compass_evaluate_tasks
    ADD COLUMN task_type VARCHAR(32) NOT NULL DEFAULT '' COMMENT '任务类型：harness 或 agent',
    ADD COLUMN aenv_instance_id VARCHAR(255) NOT NULL DEFAULT '' COMMENT 'aenv 实例 ID，agent 任务提交后回写';
