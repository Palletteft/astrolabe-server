# Megatron Bridge SFT/CPT 配置校验规则文档

> 本文档定义了 Megatron Bridge 在 SFT（监督微调）和 CPT（持续预训练）场景下的所有可配置参数、含义、取值范围及约束规则，供前端页面做前置校验使用。

---

## 一、配置结构总览

```yaml
paths:           # 路径配置：模型类型、模型路径、微调方式
model:          # 模型配置：序列长度、并行策略、精度等
train:          # 训练配置：训练多少轮、batch size 多大
optimizer:      # 优化器配置：学习率、权重衰减等
scheduler:      # 学习率调度器：学习率如何衰减
dataset:        # 数据集配置：训练数据在哪、怎么加载
peft:           # PEFT/LoRA 配置：轻量微调参数（peft != "none" 时使用）
checkpoint:     # checkpoint 配置：模型存盘规则
ddp:            # 分布式训练配置：多卡通信策略
logger:         # 日志配置：训练过程记录到哪里
rng:            # 随机种子：保证实验可复现
```

---

## 二、支持的模型类型

`paths.model_type` 允许以下值：

| model_type | 说明 | 备注 |
|-------------|------|------|
| `qwen3_600m` | Qwen3 0.6B | |
| `qwen3_1p7b` | Qwen3 1.7B | |
| `qwen3_4b` | Qwen3 4B | |
| `qwen3_8b` | Qwen3 8B | |
| `qwen3_14b` | Qwen3 14B | |
| `qwen3_32b` | Qwen3 32B | |
| `qwen3_30b_a3b` | Qwen3 30B MoE (8 experts) | |
| `qwen3_235b_a22b` | Qwen3 235B MoE (22 experts) | |
| `compass_v4_1p5b` | CompassV4 1.5B | |
| `compass_v4_6b_a1b` | CompassV4 6B MoE | |
| `compass_max` | Compass Max 245B | |

---

## 三、各配置块校验规则

### 3.1 paths（路径配置）

paths 配置告诉训练脚本：**用什么模型？模型在哪？用哪种微调方式？**

| 字段 | 类型 | 必填 | 实际意义 | 校验规则 |
|------|------|------|---------|---------|
| `model_type` | string | **SFT/CPT必填** | **模型类型**，用于选择 Megatron 的预训练配方。不同模型架构（Qwen3-8B vs Qwen3-30B-MoE）的层数、隐藏层大小、注意力头数都不同。 | 必须是上方"支持的模型类型"列表中的值 |
| `hf_model` | string | **SFT必填** | HuggingFace 格式的基座模型存放路径。容器启动后从此路径读取模型结构（config.json）和 tokenizer。 | 非空字符串 |
| `pretrained_checkpoint` | string | **CPT必填** | 已训练好的 Megatron 格式 checkpoint 路径。CPT 从这个 checkpoint 继续训练。 | 非空字符串 |
| `peft` | string | 否 | **微调方式**：<br>`none` = 全参数微调（更新所有模型权重，耗显存但效果最好）<br>`lora` = LoRA 微调（只更新少量低秩矩阵，省显存）<br>`dora` = DoRA 微调（LoRA 的变体） | 仅允许: `none` / `lora` / `dora`，默认 `none` |

**场景约束**:
- **SFT**：必填 `model_type` + `hf_model`，`peft` 可选（默认 `none`）
- **CPT**：必填 `model_type` + `pretrained_checkpoint`，不需要 `hf_model`

---

### 3.2 model（模型配置）

model 配置控制：**模型能处理多长的文本？用多少张卡并行？怎么节省显存？**

| 字段 | 类型 | 默认值 | 实际意义 | 校验规则 |
|------|------|--------|---------|---------|
| `seq_length` | int | **必填** | **序列长度**：模型一次能处理的最大 token 数。超过这个长度的文本会被截断。<br>举例：seq_length=4096 表示一次输入最多 4096 个 token（约 3000 个中文字）<br>选择依据：训练数据中最长样本的长度，不要设得过大（浪费显存） | **128 ≤ seq_length ≤ 32768**，通常为 1024/2048/4096/8192 |
| `tensor_model_parallel_size` | int | 1 | **张量并行度 (TP)**：一张卡放不下整个模型参数时，把参数切分到多张卡。<br>TP=4 表示把模型参数按第 0 维切分到 4 张卡<br>**TP 只能是 1/2/4/8**（必须是 2 的幂次） | **1 ≤ TP ≤ 8**，必须是 2 的幂次（1, 2, 4, 8） |
| `pipeline_model_parallel_size` | int | 1 | **流水线并行度 (PP)**：把模型按层切分到多张卡。比 TP 更省通信但延迟更高。<br>PP=4 表示把模型 48 层分成 4 段，每段 12 层放到不同卡上<br>通常 TP 和 PP 配合使用：TP×PP = 总并行卡数 | **1 ≤ PP ≤ 8** |
| `context_parallel_size` | int | 1 | **上下文并行度 (CP)**：把输入序列切分，多张卡并行处理不同位置的 token。用于超长序列场景，通常设为 1 即可。 | **≥ 1**，通常为 1 |
| `sequence_parallel` | bool | false | **序列并行**：配合 TP 使用。TP 把参数切分了，但若 sequence_parallel=false，同一层的激活值还是复制多份。开启后每张卡只处理序列的一部分，节省显存。<br>TP>1 时**必须开启**，否则显存不够 | TP > 1 时 **必须为 true** |
| `virtual_pipeline_model_parallel_size` | int | null | **虚拟流水线并行**：把每段流水线再细分成多个"虚拟段"，减少流水线气泡（bubble）。设为 null 表示不开启，设为 >=2 时开启。<br>通常大模型（如 30B+）才需要 | null 或 **≥ 2** |
| `pipeline_dtype` | string | "torch.bfloat16" | **模型参数数据类型**：存储模型权重和计算时使用的数据精度。<br>`bfloat16` = BF16 混合精度（推荐，动态范围大，稳定性好）<br>`float16` = FP16 混合精度（传统方案，某些场景下可能溢出） | 仅允许: `torch.bfloat16` / `torch.float16` |
| `recompute_granularity` | string | null | **重计算（Activation Checkpointing）**：不保存所有中间激活值，而是在反向传播时重新计算。<br>`full` = 对每一层都重计算（省显存最多，但训练速度慢 20-30%）<br>`selective` = 只对部分层重计算（平衡方案）<br>作用：大幅减少显存占用，允许更大 batch size | 仅允许: `full` / `selective` / null |
| `recompute_method` | string | null | **重计算方法**：当 recompute_granularity 开启时使用。<br>`uniform` = 每隔固定层数重计算一次 | 仅允许: `uniform`（当 recompute_granularity 存在时） |
| `recompute_num_layers` | int | null | **每隔多少层重计算一次**：配合 recompute_method 使用。<br>设为 1 表示每隔 1 层就重计算（最省显存）<br>设为 4 表示每隔 4 层重计算（省显存同时速度更快） | **正整数**（当 recompute_granularity 存在时） |

**关键互斥约束**:
```
IF tensor_model_parallel_size > 1 THEN sequence_parallel == true
IF pipeline_dtype == "torch.float16" THEN bf16 == false
IF recompute_granularity == "full" THEN recompute_method == "uniform"
IF recompute_granularity == "full" THEN recompute_num_layers >= 1
IF recompute_granularity == "selective" THEN recompute_num_layers == null
```

**MoE 模型专用字段**（Mix-of-Experts 大模型使用，普通模型忽略）:

| 字段 | 类型 | 实际意义 | 校验规则 |
|------|------|---------|---------|
| `expert_model_parallel_size` | int | **专家并行度 (EP)**：MoE 模型有多个"专家"网络，EP 控制把专家分配到多少张卡。 | **≥ 1**，仅 MoE 模型适用 |
| `expert_tensor_parallel_size` | int | 专家内部的张量并行度，通常配合 EP 使用 | **≥ 1** |

---

### 3.3 train（训练配置）

train 配置控制：**训练跑多久？每个 step 处理多少数据？**

| 字段 | 类型 | 必填 | 实际意义 | 校验规则 |
|------|------|------|---------|---------|
| `train_epochs` | int | **与train_iters二选一** | **训练轮次**：整个数据集完整遍历的次数。<br>train_epochs=1 表示把数据集所有样本都过一遍<br>优点：直观易懂 | **正整数 > 0**，与 train_iters 互斥 |
| `train_iters` | int | **与train_epochs二选一** | **训练迭代数**：总共执行多少个优化步骤。<br>iter 数 = (数据集样本数 × epochs) / global_batch_size<br>优点：精确控制训练步数，不受数据集大小影响 | **正整数 > 0**，与 train_epochs 互斥 |
| `global_batch_size` | int | **必填** | **全局 batch size**：每个训练 step 处理多少样本（所有卡合计）。<br>global_batch_size=32 表示每个 step 处理 32 个样本<br>作用：越大训练越稳定、loss 下降越平滑，但显存需求越高<br>**必须是 TP×PP×micro_batch_size 的整数倍** | **正整数 > 0**，需能被有效 DP 整除 |
| `micro_batch_size` | int | **必填** | **Micro batch size（每卡）**：每张卡每次前向传播处理多少样本。<br>micro_batch_size=1 表示每张卡每次处理 1 个样本<br>与 global_batch_size 关系：global_batch_size = micro_batch_size × TP × PP × 数据并行数 | **正整数 ≥ 1**，且 `micro_batch_size ≤ global_batch_size` |
| `eval_iters` | int | 否 | **评估迭代数**：每个评估周期跑多少个评估 step。<br>eval_iters=100 表示每次评估跑 100 个 step 输出指标<br>设为 0 则跳过评估 | **≥ 0**，设为 0 则跳过评估 |
| `eval_interval` | int | 否 | **评估间隔**：每训练多少个 step 做一次评估。<br>eval_interval=500 表示每 500 步评估一次 | **正整数 > 0** |
| `manual_gc` | bool | 否 | **手动垃圾回收**：大模型训练时 Python 垃圾回收会干扰训练节奏，开启后手动控制 GC 时机更流畅。<br>8B+ 模型建议开启 | 大模型建议 `true` |
| `manual_gc_interval` | int | 否 | **GC 执行间隔**：每多少个 step 执行一次垃圾回收。 | **正整数**，仅 manual_gc=true 时生效 |
| `manual_gc_eval` | bool | 否 | **评估时也执行 GC** | `true`/`false` |
| `apply_rope_fusion` | bool | 否 | **RoPE 融合优化**：把 RoPE（旋转位置编码）的计算融合到 kernel 中加速。只在 Ampere（RTX 3090/A100）或更新架构 GPU 上支持。 | `true`/`false`，仅 Ampere+ GPU 支持 |

**互斥约束**:
```
NOT (train_epochs IS NOT NULL AND train_iters IS NOT NULL)  # 二选一，不能同时设置
```

---

### 3.4 optimizer（优化器配置）

optimizer 配置控制：**怎么调整模型参数来降低 loss？学习速度多快？**

| 字段 | 类型 | 默认值 | 实际意义 | 校验规则 |
|------|------|--------|---------|---------|
| `optimizer` | string | **必填** | **优化器类型**：更新模型参数的核心算法。<br>`adam` = 经典 Adam 优化器（推荐）<br>`adamw` = Adam with Weight Decay（带权重衰减的 Adam，效果更好）<br>`sgd` = 随机梯度下降（需要配合 momentum，简单场景可用） | 仅允许: `adam` / `adamw` / `sgd` |
| `finetune_lr` | float | **SFT必填** | **SFT 学习率**：SFT 场景下的最大学习率。<br>作用：每次参数更新的步长。太大训练不稳定（loss 爆炸），太小训练太慢<br>SFT 推荐范围 1e-5 ~ 1e-4 | **1e-7 ≤ lr ≤ 1e-2**，推荐 1e-5 ~ 1e-4 |
| `lr` | float | **CPT必填** | **CPT 学习率**：CPT 场景下的学习率（与 finetune_lr 互斥）。<br>CPT 通常用比 SFT 更小的学习率，因为是在预训练基础上继续训练。 | **1e-7 ≤ lr ≤ 1e-2**，推荐 1e-6 ~ 1e-4 |
| `min_lr` | float | **必填** | **最小学习率**：学习率衰减到的最低值。<br>通常设为 max_lr 的 1/10（如 max_lr=1e-4, min_lr=1e-5） | **0 ≤ min_lr ≤ finetune_lr** |
| `weight_decay` | float | 0.01 | **权重衰减**：对模型参数施加的 L2 正则化，防止过拟合。 | **0 ≤ weight_decay ≤ 1**，通常 0.01~0.1 |
| `adam_beta1` | float | 0.9 | **Adam beta1**：梯度的一阶矩估计（动量）衰减系数。 | **0 < beta1 < 1**，通常 0.9 |
| `adam_beta2` | float | 0.98 | **Adam beta2**：梯度的二阶矩估计衰减系数。 | **0 < beta2 < 1**，通常 0.98~0.999 |
| `adam_eps` | float | 1e-8 | **Adam epsilon**：加在分母上的小常数，防止除零错误。 | **正小数**，通常 1e-8 ~ 1e-6 |
| `clip_grad` | float | 1.0 | **梯度裁剪阈值**：把梯度的 L2 范数裁剪到不超过此值。<br>作用：防止梯度爆炸，提高训练稳定性 | **正浮点数**，通常 0.5~2.0 |
| `bf16` | bool | true | **BF16 混合精度**：是否使用 BF16 格式做梯度累加和优化器状态存储。开启后显存减少约 30%。 | `true`/`false`，建议 `true` |
| `use_distributed_optimizer` | bool | true | **分布式优化器**：把优化器状态分布到多张卡上存储。<br>TP>1 或大模型时**必须开启** | 多卡建议 `true`，TP>1 时必须 `true` |

**Adam/AdamW 特定约束**:
```
IF optimizer IN ("adam", "adamw"):
    adam_beta1 ∈ (0, 1)
    adam_beta2 ∈ (0, 1)
    adam_eps > 0
```

---

### 3.5 scheduler（学习率调度器）

scheduler 配置控制：**学习率在训练过程中怎么变化？**

| 字段 | 类型 | 必填 | 实际意义 | 校验规则 |
|------|------|------|---------|---------|
| `lr_decay_style` | string | **必填** | **学习率衰减方式**：<br>`cosine` = 余弦退火（先升后降，推荐，最常用）<br>`linear` = 线性递减<br>`constant` = 保持不变（恒定学习率）<br>`inverse_linear` = 逆线性衰减 | 仅允许: `cosine` / `linear` / `constant` / `inverse_linear` |
| `lr_warmup_fraction` | float | **必填** | **学习率预热比例**：在训练开始前，用多少比例的 training step 从小学习率升到最大学习率。<br>lr_warmup_fraction=0.05 表示用前 5% 的 step 预热 | **0 ≤ lr_warmup_fraction ≤ 1**，SFT 通常 0.01~0.05 |

---

### 3.6 dataset（数据集配置）

dataset 配置控制：**训练数据从哪来？怎么加载？怎么切分？**

| 字段 | 类型 | 场景 | 实际意义 | 校验规则 |
|------|------|------|---------|---------|
| `dataset_root` | string | SFT | **数据集根目录**：SFT 训练数据存放的目录路径。目录下应包含预处理好的数据文件。 | 非空路径 |
| `seq_length` | int | SFT | **序列长度**：SFT 场景的数据最大长度，会覆盖 model.seq_length。 | 同 model.seq_length，通常保持一致 |
| `seed` | int | 否 | **数据加载随机种子**：控制数据打乱（shuffle）的随机性。 | **正整数**，默认 1234 |
| `memmap_workers` | int | 否 | **内存映射工作进程数**：用 mmap 方式读取数据的工作进程数。 | **正整数** |
| `dataloader_type` | string | 否 | **数据加载方式**：<br>`batch` = 按 batch 加载（推荐）<br>`single` = 单样本加载 | 仅允许: `batch` / `single` |
| `num_workers` | int | 否 | **DataLoader 工作进程数**：CPU 端数据预处理的进程数。num_workers=8 表示用 8 个进程并行读取数据。 | **≥ 0** |
| `do_validation` | bool | 否 | **是否做验证集评估**：训练过程中是否用验证集评估模型效果。 | `true`/`false` |
| `do_test` | bool | 否 | **是否做测试集评估**：训练结束后是否用测试集评估模型效果 | `true`/`false` |
| `packed_sequence_specs` | dict | 否 | **序列打包配置**：包含 `_target_`（固定类名）和 `packed_sequence_size`（打包序列长度）。<br>把多条短数据拼接成一条长序列，减少 padding 浪费。 | dict 结构，`packed_sequence_size` 通常与 seq_length 相同 |
| `dataset_kwargs` | dict | 否 | **数据集额外参数**：包含 `raw_data_path`（原始数据路径）等。 | dict 结构 |

**CPT 专用字段**:

| 字段 | 类型 | 实际意义 | 校验规则 |
|------|------|---------|---------|
| `data_path` | string | **CPT数据文件路径**：CPT 训练数据的前缀路径（不含后缀）。<br>CPT 数据预处理后会生成 `.bin`（数据）和 `.idx`（索引）文件，这里填文件前缀。 | 非空路径 |
| `sequence_length` | int | **CPT 序列长度**：同 seq_length | 同上 |
| `split` | string | **数据集划分比例**：train/valid/test 三部分的比例。格式为逗号分隔的整数，和为 100。 | 格式 `"train,valid,test"`，如 `"9999,8,2"` |

---

### 3.7 peft（PEFT/LoRA 配置）

peft 配置控制：**如果使用 LoRA/Dora 轻量微调，具体怎么微调？**

**注意**：当 `paths.peft == "none"` 时，整个 `peft` 配置块应被省略或删除（后端会自动处理）。

| 字段 | 类型 | 场景 | 实际意义 | 校验规则 |
|------|------|------|---------|---------|
| `dim` | int | **LoRA/Dora必填** | **LoRA 秩 (rank)**：低秩矩阵的维度大小。<br>dim=8 表示 A 是 (r×d) 形状，B 是 (d×r) 形状，r=8<br>**dim 越小，训练参数量越少，显存占用越低，但表达能力也弱** | **正整数**，通常 8/16/32/64/128 |
| `alpha` | int | **LoRA/Dora必填** | **LoRA alpha**：控制 LoRA 权重实际 scaling 系数。<br>scaling = alpha / dim<br>alpha=16, dim=8 时 scaling=2 | **正整数**，通常为 `dim` 的 1~2 倍 |
| `dropout` | float | 否 | **LoRA Dropout 率**：LoRA 矩阵计算时随机丢弃部分激活值的比例。 | **0 ≤ dropout ≤ 1**，通常 0.0~0.1 |
| `target_modules` | list[string] | **LoRA/Dora必填** | **LoRA 应用的目标模块**：指定对模型中哪些层应用 LoRA。<br>`linear_qkv` = 注意力层的 QKV 投影（最关键，推荐必选）<br>`linear_proj` = 注意力层的输出投影<br>`linear_fc1` = FFN 第一层<br>`linear_fc2` = FFN 第二层 | 至少包含一个允许值 |

**允许的 target_modules 值及含义**:

| 模块名 | 含义 | 说明 |
|--------|------|------|
| `linear_qkv` | 注意力 QKV 投影层 | **最重要，推荐包含**。包含 Query、Key、Value 三个投影 |
| `linear_proj` | 注意力输出投影 | O 投影，从 hidden_size 映射回 hidden_size |
| `linear_fc1` | FFN 第一层 | FFN 的 gate 投影，hidden_size → intermediate_size |
| `linear_fc2` | FFN 第二层 | FFN 的 up 投影，intermediate_size → hidden_size |

**LoRA 互斥约束**:
```
IF paths.peft == "lora" OR paths.peft == "dora":
    dim > 0
    alpha > 0
    target_modules 非空

IF paths.peft == "none":
    peft 配置块应被省略
```

---

### 3.8 checkpoint（Checkpoint 配置）

checkpoint 配置控制：**训练到一半的模型怎么保存和恢复？**

| 字段 | 类型 | 实际意义 | 校验规则 |
|------|------|---------|---------|
| `save` | string | **模型保存路径**：checkpoint 保存到的目录路径。 | 非空路径字符串 |
| `save_interval` | int | **按迭代数保存间隔**：每训练多少个 iteration 保存一次 checkpoint。<br>与 save_epochs 互斥，二选一 | **正整数**，与 `save_epochs` 互斥 |
| `save_epochs` | bool | **是否按 epoch 保存**：设为 true 则每个 epoch 结束后保存一次 checkpoint。 | `true`/`false`，与 `save_interval` 互斥 |
| `load` | string | **模型加载路径**：从哪个目录加载 checkpoint 恢复训练。 | 非空路径字符串 |
| `ckpt_format` | string | **Checkpoint 格式**：目前统一使用 `torch_dist` 格式（Megatron 分布式格式） | 仅允许: `torch_dist` |
| `fully_parallel_save` | bool | **全并行保存**：开启后所有 rank 并行保存 checkpoint，速度更快。 | `true`/`false` |
| `async_save` | bool | **异步保存**：开启后保存 checkpoint 不阻塞训练。大模型建议 false | `true`/`false`，大模型建议 `false` |
| `save_optim` | bool | **保存优化器状态**：恢复训练继续精调时需要设为 true。 | `true`/`false`，恢复训练时需 `true` |
| `save_rng` | bool | **保存随机状态**：用于精确复现训练过程。 | `true`/`false`，恢复训练时需 `true` |
| `load_optim` | bool | **加载优化器状态**：恢复训练时是否加载之前保存的优化器状态 | `true`/`false` |
| `load_rng` | bool | **加载随机状态**：恢复训练时是否加载之前保存的随机状态 | `true`/`false` |

**互斥约束**:
```
NOT (save_interval IS NOT NULL AND save_epochs == true)  # 二选一
```

---

### 3.9 ddp（分布式训练配置）

ddp 配置控制：**多卡训练时怎么同步梯度？要不要检查数值问题？**

| 字段 | 类型 | 默认值 | 实际意义 | 校验规则 |
|------|------|--------|---------|---------|
| `check_for_nan_in_grad` | bool | true | **检查梯度 NaN**：发现 NaN 会及时报错停止训练。 | `true`/`false` |
| `grad_reduce_in_fp32` | bool | true | **FP32 梯度聚合**：梯度在 AllReduce 同步时使用 FP32 精度，减少精度损失。 | `true`/`false` |
| `overlap_grad_reduce` | bool | true | **梯度聚合Overlap**：反向传播和梯度 AllReduce 并行执行，加速训练。 | `true`/`false` |
| `overlap_param_gather` | bool | true | **参数聚合Overlap**：参数 AllGather 和计算并行执行。 | `true`/`false` |
| `average_in_collective` | bool | true | **Collective 平均**：AllReduce 时对梯度做平均而不是求和。 | `true`/`false` |
| `use_distributed_optimizer` | bool | true | **分布式优化器**：同 optimizer.use_distributed_optimizer，保持一致即可。 | 同 optimizer.use_distributed_optimizer |
| `use_megatron_fsdp` | bool | false | **使用 Megatron FSDP**：是否启用 Megatron 实现的 FSDP。通常不需要开启。 | `true`/`false` |

---

### 3.10 logger（日志配置）

logger 配置控制：**训练过程怎么记录？输出到哪？记录什么指标？**

| 字段 | 类型 | 实际意义 | 校验规则 |
|------|------|---------|---------|
| `log_interval` | int | **日志输出间隔**：每训练多少个 step 输出一次日志。<br>log_interval=1 表示每个 step 都输出（最详细，但 IO 开销大） | **正整数** |
| `tensorboard_dir` | string | **TensorBoard 日志目录**：训练过程中所有标量指标都会写入此目录，可通过 TensorBoard 查看。 | 非空路径 |
| `log_timers_to_tensorboard` | bool | **记录计时信息到 TensorBoard**：把各阶段耗时写入 TensorBoard，便于分析训练瓶颈。 | `true`/`false` |
| `log_params_norm` | bool | **记录参数范数**：把模型参数的 L2 范数写入 TensorBoard。 | `true`/`false` |
| `log_throughput` | bool | **记录训练吞吐量**：把训练速度（tokens/sec、samples/sec）写入 TensorBoard。 | `true`/`false` |

---

### 3.11 rng（随机种子）

rng 配置控制：**怎么保证实验可复现？**

| 字段 | 类型 | 实际意义 | 校验规则 |
|------|------|---------|---------|
| `seed` | int | **全局随机种子**：设置后所有随机过程都使用这个种子，可保证两次训练结果一致。 | **正整数**，如 1234 |

---

## 四、跨配置块约束规则

### 4.1 并行度与 batch_size 约束

```
有效数据并行数 (DP) = global_batch_size / (tensor_model_parallel_size × pipeline_model_parallel_size × micro_batch_size)

要求: DP 必须是正整数
即: global_batch_size 必须能被 tensor_model_parallel_size × pipeline_model_parallel_size × micro_batch_size 整除
```

**物理含义**：
- GPU 总数 = TP × PP × DP
- 每张卡的 micro_batch_size=1 时，每个 step 需要 DP 个数据并行实例
- global_batch_size 必须平均分配到每个数据并行实例

**计算示例**:
- GPU=8, TP=4, PP=1, micro_batch_size=1 时
  - 有效 DP = global_batch_size / (4 × 1 × 1) = global_batch_size / 4
  - global_batch_size 必须是 4 的倍数，如 8, 16, 32, 64

---

### 4.2 精度约束

```
IF pipeline_dtype == "torch.float16":
    bf16 == false  # 不能同时为 float16（两种精度互斥）

IF tensor_model_parallel_size > 1:
    sequence_parallel == true  # TP > 1 时必须开 SP，否则显存不够
    use_distributed_optimizer == true  # TP > 1 时必须开分布式优化器
```

---

### 4.3 LoRA/DoRA 与 Full SFT 约束

```
IF paths.peft == "lora" OR paths.peft == "dora":
    peft.dim > 0
    peft.alpha > 0
    peft.target_modules 非空
    # LoRA 时通常不需要 recompute（显存占用本来就小）

IF paths.peft == "none":
    # Full SFT 配置（全参数微调）
    # 建议开启 recompute_granularity: full（节省显存，允许更大 batch size）
    # peft 配置块应被省略
```

---

### 4.4 SFT 与 CPT 场景区分

| 特征 | SFT | CPT |
|------|-----|-----|
| `paths.hf_model` | ✓ 必填 | ✗ 不填 |
| `paths.pretrained_checkpoint` | ✗ 不填 | ✓ 必填 |
| `paths.model_type` | ✓ 必填 | ✓ 必填 |
| `train.train_epochs` | ✓ 常用 | ✗ 不填 |
| `train.train_iters` | ✓ | ✓ 常用 |
| `dataset.dataset_root` | ✓ 必填 | ✗ 不填 |
| `dataset.data_path` | ✗ 不填 | ✓ 必填 |
| `optimizer.finetune_lr` | ✓ 必填 | ✗ 不填 |
| `optimizer.lr` | ✗ 不填 | ✓ 必填 |

---

## 五、约束规则分类

### 5.1 严格约束（阻止创建）

这些约束触发时，**前端禁用提交按钮**，用户在修复前无法创建实验。

| 编号 | 约束规则 | 触发条件 | 错误信息 |
|------|----------|----------|----------|
| S01 | train_epochs / train_iters 二选一 | `train.train_epochs` 和 `train.train_iters` 同时存在且均非 null | `train_epochs 和 train_iters 不能同时设置，请只填其中一个` |
| S02 | TP>1 时必须开 SP | `tensor_model_parallel_size > 1` 且 `sequence_parallel == false` | `tensor_model_parallel_size > 1 时 sequence_parallel 必须为 true` |
| S03 | TP>1 时必须开分布式优化器 | `tensor_model_parallel_size > 1` 且 `use_distributed_optimizer == false` | `tensor_model_parallel_size > 1 时 use_distributed_optimizer 必须为 true` |
| S04 | bf16 和 float16 互斥 | `pipeline_dtype == "torch.float16"` 且 `bf16 == true` | `pipeline_dtype 为 float16 时 bf16 必须为 false，两者不能同时使用` |
| S05 | SFT 必填 hf_model | `task_type == "SFT"` 且 `paths.hf_model` 为空 | `SFT 训练需要设置 paths.hf_model 指定模型路径` |
| S06 | CPT 必填 pretrained_checkpoint | `task_type == "CPT"` 且 `paths.pretrained_checkpoint` 为空 | `CPT 训练需要设置 paths.pretrained_checkpoint 指定预训练 checkpoint` |
| S07 | 必填 model_type | `paths.model_type` 为空或不在支持列表中 | `必须选择有效的 model_type` |
| S08 | SFT 必填 finetune_lr | `task_type == "SFT"` 且 `optimizer.finetune_lr` 为空 | `SFT 训练需要设置 optimizer.finetune_lr 指定学习率` |
| S09 | CPT 必填 lr | `task_type == "CPT"` 且 `optimizer.lr` 为空 | `CPT 训练需要设置 optimizer.lr 指定学习率` |
| S10 | SFT 必填训练时长 | `task_type == "SFT"` 且 `train_epochs` 和 `train_iters` 均为空 | `SFT 训练需要设置 train_epochs 或 train_iters 指定训练时长` |
| S11 | CPT 必填训练时长 | `task_type == "CPT"` 且 `train_epochs` 和 `train_iters` 均为空 | `CPT 训练需要设置 train_epochs 或 train_iters 指定训练时长` |
| S12 | SFT 必填 dataset_root | `task_type == "SFT"` 且 `dataset.dataset_root` 为空 | `SFT 训练需要设置 dataset.dataset_root 指定数据集路径` |
| S13 | CPT 必填 data_path | `task_type == "CPT"` 且 `dataset.data_path` 为空 | `CPT 训练需要设置 dataset.data_path 指定数据文件路径` |
| S14 | TP 必须为 2 的幂次 | `tensor_model_parallel_size` 不是 1/2/4/8 | `tensor_model_parallel_size 必须是 1、2、4 或 8` |
| S15 | seq_length 范围 | `seq_length < 128` 或 `seq_length > 32768` | `seq_length 必须在 128 到 32768 之间` |
| S16 | micro_batch_size 至少为 1 | `micro_batch_size < 1` | `micro_batch_size 必须大于等于 1` |
| S17 | LoRA/DoRA 必填 dim | `peft in ("lora", "dora")` 且 `dim` 为空或 ≤ 0 | `使用 LoRA/DoRA 微调时 peft.dim 为必填字段，必须大于 0` |
| S18 | LoRA/DoRA 必填 alpha | `peft in ("lora", "dora")` 且 `alpha` 为空或 ≤ 0 | `使用 LoRA/DoRA 微调时 peft.alpha 为必填字段，必须大于 0` |
| S19 | LoRA/DoRA 必填 target_modules | `peft in ("lora", "dora")` 且 `target_modules` 为空列表 | `使用 LoRA/DoRA 微调时 peft.target_modules 为必填字段，至少选择一个模块` |
| S20 | peft.dim 必须为正整数 | `peft in ("lora", "dora")` 且 `dim < 1` | `peft.dim 必须大于等于 1` |
| S21 | peft.alpha 必须为正整数 | `peft in ("lora", "dora")` 且 `alpha < 1` | `peft.alpha 必须大于等于 1` |
| S22 | recompute_method 依赖 recompute_granularity | `recompute_method` 存在但 `recompute_granularity` 为空 | `recompute_method 必须在 recompute_granularity 设置后才能配置` |
| S39 | selective 模式下 recompute_num_layers 必须为 null | `recompute_granularity == "selective"` 且 `recompute_num_layers` 非空 | `recompute_granularity 为 selective 时，recompute_num_layers 必须为 null` |
| S40 | full 模式下 recompute_num_layers 必须 >= 1 | `recompute_granularity == "full"` 且 `recompute_num_layers` 为空或 < 1 | `recompute_granularity 为 full 时，recompute_num_layers 必须设置为正整数 (>= 1)` |
| S23 | save_interval 和 save_epochs 互斥 | `save_interval` 和 `save_epochs` 同时设置 | `save_interval 和 save_epochs 不能同时设置，请只填其中一个` |
| S24 | global_batch_size 必须大于 0 | `global_batch_size <= 0` | `global_batch_size 必须大于 0` |
| S25 | eval_interval 必须大于 0 | `eval_interval <= 0` 且 `eval_iters > 0` | `eval_interval 必须大于 0` |
| S26 | lr_decay_style 必须设置 | `lr_decay_style` 为空 | `必须设置 lr_decay_style 指定学习率衰减方式` |

---

### 5.2 宽松约束（警告后允许创建）

这些约束触发时，**前端弹窗警告用户**，用户确认后可继续创建。

#### 5.2.1 严重警告（需仔细确认）

| 编号 | 约束规则 | 触发条件 | 警告信息 |
|------|----------|----------|----------|
| W01 | global_batch_size 无法整除 | `global_batch_size % (TP × PP × micro_batch_size) != 0` | `global_batch_size 无法被 TP×PP×micro_batch_size 整除，当前值会导致部分 GPU 空闲，建议调整为 X 的倍数` |
| W02 | micro_batch_size 超过 global_batch_size | `micro_batch_size > global_batch_size` | `micro_batch_size 不能大于 global_batch_size，建议调小 micro_batch_size 或调大 global_batch_size` |
| W03 | min_lr 超过学习率 | `min_lr > finetune_lr` | `min_lr 不应大于学习率 finetune_lr，建议将 min_lr 调整为 X` |

#### 5.2.2 一般警告

| 编号 | 约束规则 | 触发条件 | 警告信息 |
|------|----------|----------|----------|
| W04 | SFT 学习率偏高 | `task_type == "SFT"` 且 `finetune_lr > 1e-3` | `SFT 场景 finetune_lr 建议不超过 1e-3，当前值偏大可能导致训练不稳定` |
| W05 | SFT 学习率偏低 | `task_type == "SFT"` 且 `finetune_lr < 1e-6` | `SFT 场景 finetune_lr 建议不低于 1e-6，当前值偏小可能导致训练效果不佳` |
| W06 | CPT 学习率偏高 | `task_type == "CPT"` 且 `lr > 5e-4` | `CPT 场景 lr 建议不超过 5e-4，当前值偏大可能导致训练不稳定` |
| W07 | warmup 比例过大 | `lr_warmup_fraction > 0.05` | `建议 lr_warmup_fraction 不超过 0.05，当前值偏大可能影响收敛` |
| W08 | eval 配置矛盾 | `eval_interval > 0` 但 `eval_iters == 0` | `已设置评估间隔但评估迭代数为 0，这将跳过评估，是否继续？` |
| W09 | checkpoint 保存间隔过长 | `save_interval > 10000` | `checkpoint 保存间隔较大，建议不超过 10000 步，避免丢失太多训练进度` |
| W10 | adam_eps 过小 | `optimizer IN ("adam", "adamw")` 且 `adam_eps < 1e-8` | `adam_eps 小于 1e-8 可能导致数值不稳定，建议不低于 1e-8` |

#### 5.2.3 信息提示

| 编号 | 约束规则 | 触发条件 | 提示信息 |
|------|----------|----------|----------|
| I01 | Full SFT 未开启 recompute | `peft == "none"` 且 `seq_length >= 4096` 且 `recompute_granularity` 未设置 | `Full SFT 场景且序列长度较大时，建议开启 recompute_granularity 以节省显存` |
| I02 | LoRA/DoRA 场景开启 recompute | `peft in ("lora", "dora")` 且 `recompute_granularity` 被设置 | `LoRA/DoRA 微调本身显存占用较低，建议关闭 recompute_granularity 以提升训练速度` |
| I03 | weight_decay 过小 | `weight_decay < 0.001` | `weight_decay 过小可能影响正则化效果，建议不低于 0.001` |
| I04 | clip_grad 过小 | `clip_grad < 0.1` | `clip_grad 过小可能限制参数更新，建议不低于 0.1` |
| I05 | clip_grad 过大 | `clip_grad > 10.0` | `clip_grad 过大可能无法有效防止梯度爆炸，建议不超过 10.0` |
| I06 | 未设置 random seed | `rng.seed` 未设置 | `建议设置 rng.seed 以保证实验可复现` |
| I07 | 大模型未开启 manual_gc | `seq_length >= 8192` 且 `manual_gc == false` | `大序列场景建议开启 manual_gc 以提升训练稳定性` |
| I08 | num_workers 为 0 | `num_workers == 0` | `num_workers 为 0 可能导致数据加载成为瓶颈，建议设置为 4-8` |

---

## 六、校验流程

```
用户填写配置
     ↓
点击"创建实验"
     ↓
执行严格约束校验（S01-S26）
     ↓
┌─────────────────────────────────┐
│  任一严格约束触发？              │
│    ├─ 是 → 显示错误，阻止提交    │
│    └─ 否 → 继续                 │
└─────────────────────────────────┘
     ↓
执行宽松约束校验（W01-W10, I01-I08）
     ↓
┌─────────────────────────────────┐
│  任一严重警告触发？              │
│    ├─ 是 → 强警告弹窗，需确认    │
│    └─ 否 → 继续                 │
└─────────────────────────────────┘
     ↓
┌─────────────────────────────────┐
│  任一一般警告触发？              │
│    ├─ 是 → 普通警告弹窗          │
│    └─ 否 → 继续                 │
└─────────────────────────────────┘
     ↓
┌─────────────────────────────────┐
│  任一信息提示触发？              │
│    ├─ 是 → 显示提示（可折叠）    │
│    └─ 否 → 完成                 │
└─────────────────────────────────┘
     ↓
提交创建实验
```

---

## 七、前端 UI 建议

### 7.1 严格约束
- 表单项下方直接显示红色错误提示
- 对应表单项边框变红
- 提交按钮置灰禁用
- 修复后自动解除

### 7.2 宽松约束
- **严重警告（W01-W03）**：红色弹窗，需要用户输入"仍然创建"才能确认
- **一般警告（W04-W10）**：橙色弹窗，用户点击"知道了"即可继续
- **信息提示（I01-I08）**：蓝色提示条，可折叠展开，用户可直接忽略

---

## 八、约束规则汇总表

| 类型 | 数量 | 编号 |
|------|------|------|
| 严格约束 | 28 条 | S01-S26, S39-S40 |
| 严重警告 | 3 条 | W01-W03 |
| 一般警告 | 7 条 | W04-W10 |
| 信息提示 | 8 条 | I01-I08 |
| **合计** | **46 条** | |

---

## 九、数值范围速查表

| 参数 | 最小值 | 最大值 | 推荐值 |
|------|--------|--------|--------|
| `seq_length` | 128 | 32768 | 1024, 2048, 4096, 8192 |
| `tensor_model_parallel_size` | 1 | 8 | 1, 2, 4, 8（必须是 2 的幂次） |
| `pipeline_model_parallel_size` | 1 | 8 | 1, 2, 4 |
| `context_parallel_size` | 1 | - | 1 |
| `train_epochs` | 1 | - | 1~10 |
| `train_iters` | 1 | - | 1000~100000 |
| `global_batch_size` | 1 | - | 8, 16, 32, 64 |
| `micro_batch_size` | 1 | global_batch_size | 1, 2, 4, 8 |
| `finetune_lr` / `lr` | 1e-7 | 1e-2 | 1e-5 ~ 1e-4 (SFT), 1e-6 ~ 1e-4 (CPT) |
| `min_lr` | 0 | finetune_lr | lr 的 1/10 |
| `weight_decay` | 0 | 1 | 0.01 ~ 0.1 |
| `adam_beta1` | 0 (不含) | 1 (不含) | 0.9 |
| `adam_beta2` | 0 (不含) | 1 (不含) | 0.98 ~ 0.999 |
| `adam_eps` | > 0 | - | 1e-8 ~ 1e-6 |
| `clip_grad` | > 0 | - | 0.5 ~ 2.0 |
| `lr_warmup_fraction` | 0 | 1 | 0.01 ~ 0.05 |
| `peft.dim` | 1 | - | 8, 16, 32, 64 |
| `peft.alpha` | 1 | - | dim 的 1~2 倍 |
| `peft.dropout` | 0 | 1 | 0.0 ~ 0.1 |

---

## 十、依赖关系图

```
paths.peft
    ├── "none"  → Full SFT（全参数微调）
    │              └── 建议开启 recompute_granularity: full
    ├── "lora"  → LoRA 微调
    │              └── 必填: peft.dim, peft.alpha, peft.target_modules
    └── "dora"  → DoRA 微调
                   └── 必填: 同 LoRA

paths.model_type (SFT/CPT 必填)
    └── qwen3_600m / qwen3_1p7b / qwen3_4b / qwen3_8b /
        qwen3_14b / qwen3_32b / qwen3_30b_a3b / qwen3_235b_a22b /
        compass_v4_1p5b / compass_v4_6b_a1b / compass_max

optimizer.optimizer
    ├── "adam"  → 需配: adam_beta1, adam_beta2, adam_eps
    ├── "adamw" → 需配: adam_beta1, adam_beta2, adam_eps
    └── "sgd"   → 可配: momentum (如有)

model.tensor_model_parallel_size
    ├── 1       → sequence_parallel 可为 false
    └── >1      → sequence_parallel 必须为 true
                   use_distributed_optimizer 必须为 true

train (二选一)
    ├── train_epochs  (常用 SFT)
    └── train_iters   (常用 CPT)
```

---

*文档版本: v2.0*
*最后更新: 2026-04-08*
