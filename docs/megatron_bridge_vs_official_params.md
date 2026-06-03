# Megatron Bridge 与官方 Megatron-LM 参数对比

> 本文档对比你的项目 (Megatron Bridge) 与 NVIDIA 官方 Megatron-LM 的参数差异
>
> **官方文档**: https://docs.nvidia.com/megatron-lm/

---

## 一、参数架构对比

### 1.1 官方 Megatron-LM

官方 Megatron-LM 使用**扁平/深层嵌套**的参数结构，主要通过 Python 代码中的 `megatron.core` 模块类属性传递参数：

```python
# 官方方式（代码中直接赋值）
model_provider.tensor_model_parallel_size = tp
model_provider.pipeline_model_parallel_size = pp
model_provider.recompute_granularity = "full"
```

**参数来源**：
- `megatron/core/arguments.py` — 命令行 `--tensor-model-parallel-size` 等
- `megatron/core/config.py` — 分布式配置对象
- `megatron/core/models/` — 模型类属性

### 1.2 你的项目 (Megatron Bridge)

使用**分组顶层命名空间**的 YAML 结构：

```yaml
# 你的项目方式（YAML 分组）
paths:
  model_type: qwen3_8b
  hf_model: /path/to/model
  peft: lora

model:
  tensor_model_parallel_size: 4
  pipeline_model_parallel_size: 1
  sequence_parallel: true
  recompute_granularity: full

train:
  global_batch_size: 32
  micro_batch_size: 1
```

**参数来源**：
- `finetuning/run_sft.py` — 通过 `megatron.bridge` recipe + OmegaConf 合并
- `pipeline/pipeline_config.py` — 从 YAML 解析到 Pydantic 模型

---

## 二、参数对应关系表

### 2.1 模型并行策略

| 官方 Megatron-LM (CLI/代码) | 你的项目 (YAML) | 类型 | 默认值 | 说明 |
|---------------------------|----------------|------|--------|------|
| `--tensor-model-parallel-size` | `model.tensor_model_parallel_size` | int | 1 | 张量并行度，必须是 2 的幂次 |
| `--pipeline-model-parallel-size` | `model.pipeline_model_parallel_size` | int | 1 | 流水线并行度 |
| `--context-parallel-size` | `model.context_parallel_size` | int | 1 | 上下文并行度 |
| `--sequence-parallel` | `model.sequence_parallel` | bool | false | 序列并行（TP>1 时必须为 true） |
| `--num-layers-per-virtual-pipeline-stage` | `model.virtual_pipeline_model_parallel_size` | int/null | null | 虚拟流水线并行 stage 数 |
| `--expert-model-parallel-size` | `model.expert_model_parallel_size` | int | 1 | 专家并行度（MoE 专用） |
| `--expert-tensor-parallel-size` | `model.expert_tensor_parallel_size` | int | 1 | 专家内部张量并行 |
| `--moe-grouped-gemm` | `model.moe_grouped_gemm` | bool | - | MoE GEMM 优化（MoE 专用） |

### 2.2 模型精度与数据类型

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `pipeline_dtype` | `model.pipeline_dtype` | string | `"torch.bfloat16"` | 模型参数精度: `torch.bfloat16` / `torch.float16` |
| `bf16` | `optimizer.bf16` | bool | true | BF16 混合精度 |
| `params_dtype` | 同 pipeline_dtype | - | - | 参数数据类型（由 pipeline_dtype 推导） |

### 2.3 激活重计算 (Activation Checkpointing)

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `recompute_granularity` | `model.recompute_granularity` | string/null | null | `full` / `selective` / null |
| `recompute_method` | `model.recompute_method` | string/null | null | `uniform`（仅 recompute_granularity 存在时） |
| `recompute_num_layers` | `model.recompute_num_layers` | int/null | null | 每隔多少层重计算 |

### 2.4 训练参数

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `--seq-length` | `model.seq_length` | int | 必填 | 最大序列长度 |
| `--micro-batch-size` | `train.micro_batch_size` | int | 必填 | 每卡 micro batch size |
| `--global-batch-size` | `train.global_batch_size` | int | 必填 | 全局 batch size |
| `train_epochs` | `train.train_epochs` | int/null | null | 训练轮次（与 train_iters 二选一） |
| `train_iters` | `train.train_iters` | int/null | null | 训练迭代数（与 train_epochs 二选一） |
| `eval_iters` | `train.eval_iters` | int | 0 | 评估迭代数 |
| `eval_interval` | `train.eval_interval` | int | - | 评估间隔（步数） |

### 2.5 优化器参数

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `optimizer` | `optimizer.optimizer` | string | `"adam"` | `adam` / `adamw` / `sgd` |
| `lr` | `optimizer.lr`（CPT）/ `optimizer.finetune_lr`（SFT） | float | 必填 | 学习率 |
| `min_lr` | `optimizer.min_lr` | float | - | 最小学习率 |
| `weight_decay` | `optimizer.weight_decay` | float | 0.01 | 权重衰减 |
| `beta1` / `adam_beta1` | `optimizer.adam_beta1` | float | 0.9 | Adam 动量衰减系数 |
| `beta2` / `adam_beta2` | `optimizer.adam_beta2` | float | 0.98 | Adam 二阶矩衰减系数 |
| `eps` / `adam_eps` | `optimizer.adam_eps` | float | 1e-8 | Adam epsilon |
| `clip_grad` | `optimizer.clip_grad` | float | 1.0 | 梯度裁剪阈值 |

### 2.6 分布式优化器

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `--use-distributed-optimizer` | `optimizer.use_distributed_optimizer` | bool | true | 启用分布式优化器 |
| `--data-parallel-sharding-strategy` | - | string | `no_shard` | DDP 分片策略: `no_shard` / `optim` / `optim_grads` / `optim_grads_params` |

### 2.7 学习率调度器

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `lr_decay_style` | `scheduler.lr_decay_style` | string | 必填 | `cosine` / `linear` / `constant` / `inverse_linear` |
| `lr_warmup_fraction` | `scheduler.lr_warmup_fraction` | float | 必填 | 学习率预热比例 |

### 2.8 DDP 通信优化

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `--overlap-grad-reduce` | `ddp.overlap_grad_reduce` | bool | true | 反向传播与梯度 AllReduce 并行 |
| `--overlap-param-gather` | `ddp.overlap_param_gather` | bool | true | 参数 AllGather 与计算并行 |
| `--tp-comm-overlap` | - | flag | - | TP 通信与计算重叠 |
| `grad_reduce_in_fp32` | `ddp.grad_reduce_in_fp32` | bool | true | FP32 梯度聚合 |
| `average_in_collective` | `ddp.average_in_collective` | bool | true | AllReduce 时对梯度做平均 |
| `--use-megatron-fsdp` | `ddp.use_megatron_fsdp` | bool | false | 使用 Megatron FSDP |

### 2.9 Checkpoint 配置

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `checkpoint.save` | `checkpoint.save` | string | 必填 | checkpoint 保存路径 |
| `checkpoint.save_interval` | `checkpoint.save_interval` | int/null | null | 按步数保存间隔 |
| `checkpoint.save_epochs` | `checkpoint.save_epochs` | bool | null | 按 epoch 保存 |
| `checkpoint.load` | `checkpoint.load` | string | - | checkpoint 加载路径 |
| `checkpoint.ckpt_format` | `checkpoint.ckpt_format` | string | `"torch_dist"` | checkpoint 格式 |
| `checkpoint.fully_parallel_save` | `checkpoint.fully_parallel_save` | bool | - | 全并行保存 |
| `checkpoint.async_save` | `checkpoint.async_save` | bool | false | 异步保存 |
| `checkpoint.save_optim` | `checkpoint.save_optim` | bool | - | 保存优化器状态 |
| `checkpoint.save_rng` | `checkpoint.save_rng` | bool | - | 保存随机状态 |
| `checkpoint.load_optim` | `checkpoint.load_optim` | bool | - | 加载优化器状态 |
| `checkpoint.load_rng` | `checkpoint.load_rng` | bool | - | 加载随机状态 |

### 2.10 数据集配置

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `dataset.dataset_root` | `dataset.dataset_root` | string | - | 数据集根目录 |
| `dataset.seq_length` | `dataset.seq_length` | int | - | 数据序列长度 |
| `dataset.seed` | `dataset.seed` | int | 1234 | 数据加载随机种子 |
| `dataset.dataloader_type` | `dataset.dataloader_type` | string | `"batch"` | `batch` / `single` |
| `dataset.num_workers` | `dataset.num_workers` | int | - | DataLoader worker 数 |
| `dataset.do_validation` | `dataset.do_validation` | bool | false | 是否做验证 |
| `dataset.do_test` | `dataset.do_test` | bool | false | 是否做测试 |
| `packed_sequence` | `dataset.packed_sequence_specs` | dict | - | 序列打包配置 |

### 2.11 PEFT/LoRA 配置（你的项目自定义扩展）

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| **（无官方对应）** | `paths.peft` | string | `"none"` | 微调方式: `none` / `lora` / `dora` |
| **（无官方对应）** | `peft.dim` | int | - | LoRA 秩 (rank) |
| **（无官方对应）** | `peft.alpha` | int | - | LoRA alpha scaling |
| **（无官方对应）** | `peft.dropout` | float | 0.0 | LoRA dropout 率 |
| **（无官方对应）** | `peft.target_modules` | list | - | 目标模块: `linear_qkv` / `linear_proj` / `linear_fc1` / `linear_fc2` |

### 2.12 日志与随机种子

| 官方 Megatron-LM | 你的项目 | 类型 | 默认值 | 说明 |
|-----------------|----------|------|--------|------|
| `logger.log_interval` | `logger.log_interval` | int | - | 日志输出间隔 |
| `logger.tensorboard_dir` | `logger.tensorboard_dir` | string | - | TensorBoard 日志目录 |
| `logger.log_timers_to_tensorboard` | `logger.log_timers_to_tensorboard` | bool | - | 记录计时信息 |
| `logger.log_params_norm` | `logger.log_params_norm` | bool | - | 记录参数范数 |
| `logger.log_throughput` | `logger.log_throughput` | bool | - | 记录训练吞吐量 |
| `rng.seed` | `rng.seed` | int | - | 全局随机种子 |

### 2.13 你的项目自定义扩展参数（官方 Megatron-LM 无直接对应）

| 参数 | 类型 | 说明 |
|------|------|------|
| `train.manual_gc` | bool | 手动垃圾回收控制 |
| `train.manual_gc_interval` | int | GC 执行间隔 |
| `train.manual_gc_eval` | bool | 评估时是否执行 GC |
| `train.apply_rope_fusion` | bool | RoPE 融合优化（仅 Ampere+ GPU） |
| `train.fused_single_qkv_rope` | bool | QKV+RoPE 融合（MoE 模型） |
| `model.account_for_embedding_in_pipeline_split` | bool | embedding 计入 pipeline 分割 |
| `model.account_for_loss_in_pipeline_split` | bool | loss 计入 pipeline 分割 |
| `optimizer.finetune_lr` | float | SFT 专用学习率（区别于 CPT 的 `lr`） |
| `dataset.memmap_workers` | int | mmap 读取的工作进程数 |
| `dataset.dataset_kwargs` | dict | 包含 `raw_data_path` 等 |

---

## 三、参数名映射规则

### 3.1 命名风格差异

| 官方风格 | 你的项目风格 | 示例 |
|----------|------------|------|
| CLI 缩写: `--tensor-model-parallel-size` | YAML 扁平: `tensor_model_parallel_size` | 基本一致 |
| 内部代码: `recompute_granularity` | YAML: `recompute_granularity` | 完全一致 |
| Adam 参数: `beta1`, `beta2`, `eps` | YAML: `adam_beta1`, `adam_beta2`, `adam_eps` | 你的项目加了 `adam_` 前缀以明确所属 |
| 学习率: `lr` | 区分: `finetune_lr`（SFT）/ `lr`（CPT） | 你的项目做了语义细分 |

### 3.2 顶层分组差异

官方 Megatron-LM **无固定的顶级分组**，你的项目将参数组织为：

```
paths.*    — 路径与任务类型（你的项目新增）
model.*    — 模型结构与并行策略
train.*    — 训练配置
optimizer.* — 优化器配置
scheduler.* — 学习率调度
dataset.*  — 数据集配置
peft.*     — PEFT 配置（你的项目新增）
checkpoint.* — checkpoint 配置
ddp.*      — DDP 通信配置（你的项目分组）
logger.*   — 日志配置
rng.*      — 随机种子
```

---

## 四、官方 Megatron-LM 独有参数

以下参数在你的项目 YAML 中**无直接对应字段**（由 `megatron.bridge` recipe 自动设置或通过其他方式管理）：

| 参数 | 说明 |
|------|------|
| `--num-layers` | transformer 层数（由 recipe 自动根据 model_type 设置） |
| `--hidden-size` | 隐藏层维度（由 recipe 自动设置） |
| `--num-attention-heads` | 注意力头数（由 recipe 自动设置） |
| `--num-experts` | MoE 总专家数（由 recipe 自动设置） |
| `--ffn-hidden-size` | FFN 隐藏层维度（由 recipe 自动设置） |
| `--vocab-size` | 词表大小（由 tokenizer 自动确定） |
| `--max-position-embeddings` | 最大位置编码长度 |
| `--rms-norm-eps` | RMS Norm epsilon |
| `--layernorm-eps` | LayerNorm epsilon |
| `--micro-batch-size-tolerance` | micro batch 容差 |
| `--log-interval` | 日志间隔（你的项目在 `logger.log_interval`） |
| `--tensorboard-dir` | TensorBoard 目录（你的项目在 `logger.tensorboard_dir`） |
| `--checkpoint-dir` | checkpoint 目录 |
| `--no-load-optim` | 不加载优化器状态 |
| `--no-load-rng` | 不加载随机状态 |
| `--no-save` | 不保存 checkpoint |
| `--save-interval-timer` | 基于计时器的保存间隔 |

---

## 五、你的项目独有参数

以下参数是 **Megatron Bridge 自定义扩展**，官方 Megatron-LM 中无直接对应：

| 参数 | 说明 | 使用场景 |
|------|------|---------|
| `paths.model_type` | 模型类型标识符 | 选择预训练配方（qwen3_8b / compass_v4_1p5b 等） |
| `paths.peft` | 微调方式 | `none`（全参数）/ `lora` / `dora` |
| `optimizer.finetune_lr` | SFT 学习率 | 区分 SFT 和 CPT 的学习率字段 |
| `train.manual_gc` | 手动垃圾回收 | 大模型训练时控制 GC 时机 |
| `train.manual_gc_interval` | GC 间隔 | 配合 manual_gc 使用 |
| `train.manual_gc_eval` | 评估时 GC | 配合 manual_gc 使用 |
| `train.apply_rope_fusion` | RoPE 融合 | 加速 RoPE 计算（仅 Ampere+） |
| `train.fused_single_qkv_rope` | QKV+RoPE 融合 | MoE 模型专用优化 |
| `model.account_for_embedding_in_pipeline_split` | embedding pipeline 分割 | 调整 pipeline 并行分配 |
| `model.account_for_loss_in_pipeline_split` | loss pipeline 分割 | 调整 pipeline 并行分配 |
| `dataset.dataset_root` | 数据集根目录 | SFT 数据集路径管理 |
| `dataset.memmap_workers` | mmap 工作进程 | 优化数据加载 |
| `dataset.packed_sequence_specs` | 序列打包配置 | 减少 padding 浪费 |
| `dataset.dataset_kwargs` | 数据集额外参数 | 包含 raw_data_path 等 |
| `peft.dim` | LoRA 秩 | 控制 LoRA 参数量 |
| `peft.alpha` | LoRA alpha | 控制 LoRA 权重 scaling |
| `peft.target_modules` | LoRA 目标模块 | 指定应用 LoRA 的层 |
| `ddp.*` 分组 | DDP 配置分组 | 将 DDP 相关参数组织在一起 |

---

## 六、关键差异总结

| 维度 | 官方 Megatron-LM | 你的项目 (Megatron Bridge) |
|------|-----------------|--------------------------|
| **参数来源** | 代码中 `model_provider.xxx = n` 或 `--xxx` CLI 参数 | 统一 YAML 文件，通过 OmegaConf 合并 |
| **模型架构** | 需要手动指定 `num_layers`, `hidden_size`, `num_heads` | 由 `model_type` recipe 自动推导 |
| **PEFT 支持** | 无内置 LoRA，需自行实现 | 内置 `peft` 块支持 lora/dora |
| **配置方式** | 扁平/深层嵌套，混乱 | 清晰分组 (paths/model/train/optimizer...) |
| **SFT/CPT 区分** | 只有 `lr` | 区分 `finetune_lr`（SFT）和 `lr`（CPT） |
| **Checkpoint** | 多格式混用 | 统一 `torch_dist` 格式 |
| **数据加载** | 需要手动处理 | 通过 `dataset.dataset_kwargs.raw_data_path` 注入 |

---

## 七、官方文档链接

| 资源 | 链接 |
|------|------|
| **Megatron-LM GitHub** | https://github.com/NVIDIA/Megatron-LM |
| **Megatron-Core API** | https://docs.nvidia.com/megatron-lm/core/html/core/index.html |
| **Parallelism 指南** | https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html |
| **Checkpointing** | https://docs.nvidia.com/megatron-lm/core/html/features/checkpointing.html |
| **分布式优化器** | https://docs.nvidia.com/megatron-lm/core/html/features/distributed_optimizer.html |
| **Activation Recompute** | https://docs.nvidia.com/megatron-lm/core/html/features/recompute.html |
| **PEFT/LoRA** | https://docs.nvidia.com/megatron-lm/core/html/features/peft.html |
| **Quick Start** | https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html |

---

*文档版本: v1.0*
*最后更新: 2026-04-08*
