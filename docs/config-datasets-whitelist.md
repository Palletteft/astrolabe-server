# 数据集白名单与角色配置说明

配置项 **`compass_datasets_white_list`** 同时用于「开白」和「角色」：在给用户开白时即可指定其数据集权限角色。

- **命名空间**：与现有一致，如 `llmadminplt` / `compass_llm_{env}_default`。
- **环境变量兜底**：`COMPASS_DATASETS_WHITE_LIST`（配置中心不可用时使用）。

## 配置格式

JSON 数组，每项为对象，包含 `email`，可选 `role`（缺省为 `full`）：

```json
[
  { "email": "admin@company.com", "role": "full" },
  { "email": "algo@company.com", "role": "algorithm" }
]
```

- **role 取值**：
  - `full`：完整权限（可管理 Token、数据预览无限制、可下载/获取文件列表）。
  - `algorithm`：算法角色（可管理 Token；**仅对评测集**：Web 预览≤10 行、`get_dataset_config_info` 不返回文件列表、禁止通过 SDK 拉取评测集数据）。

评测集判定与门户列表一致：当前版本 `metadata.benchmark` 存在且非空（非空字符串或非空数组）。

## 行为说明

| 能力           | full | algorithm（非评测集） | algorithm（评测集） |
|----------------|------|----------------------|---------------------|
| 创建/管理 Token | ✅   | ✅                    | ✅                  |
| Web 数据预览（行数） | 无限制 | 无限制                | 仅前 10 行          |
| get_dataset_config_info 文件列表 | 返回 | 返回                  | 不返回（仅 config） |
| SDK / S3 下载评测集 | ✅   | ✅                    | ❌                  |

白名单列表 = 配置中所有出现的邮箱（不论 role）。算法角色列表 = 配置中 `role` 为 `algorithm` 的邮箱。
