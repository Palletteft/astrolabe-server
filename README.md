# Astrolabe Server

## 运行项目
```shell
git clone gitlab@git.garena.com:shopee/llm/engineering/astrolabe-server.git

cd astrolabe-server

sh ./run.sh
```

**直接运行启动脚本**

使用`uv/poetry`+`pyproject.toml`管理项目，可直接运行`run.sh`脚本安装项目管理工具以及项目依赖。


**Debug项目**

有两种方式在 PyCharm 中调试项目：

**方式1：使用 uvicorn 命令调试（推荐，避免 Python 3.13 兼容性问题）**

1. 打开 PyCharm，点击右上角的运行配置下拉菜单，选择 `Edit Configurations...`
2. 点击左上角 `+` 号，选择 `Python`
3. 配置如下：
   - **Name**: `Debug Uvicorn Server`
   - **Module name**: `uvicorn`（重要：选择 Module，不是 Script）
   - **Parameters**: `app.main:app --host 0.0.0.0 --port 8080 --reload`
   - **Python interpreter**: 选择项目的虚拟环境（`.venv`）
   - **Working directory**: 项目根目录（`/Users/zhengchen.cz/astrolabe-server`）
   - 可选：勾选 `Emulate terminal in output console` 以获得更好的输出显示
4. 点击 `OK` 保存配置
5. 选择该配置，点击 Debug 按钮即可开始调试

**方式2：直接运行 main.py**

通过`Pycharm`的Debug功能执行根目录中的`main.py`文件，即可进行debug。

> **注意**：如果使用 Python 3.13 且遇到 `loop_factory` 错误，请使用方式1或设置环境变量 `PYDEVD_USE_FRAME_EVAL=NO`

## 项目结构

```
astrolabe_server/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI应用入口，生命周期管理
│   │
│   ├── core/                # 核心功能模块（框架类、可重复使用的逻辑）
│   │   ├── __init__.py
│   │   ├── exceptions.py    # 异常处理（AppException、异常处理器）
│   │   └── middleware.py    # 中间件（RequestContextMiddleware）
│   │
│   ├── utils/               # 工具函数模块
│   │   ├── __init__.py
│   │   └── common.py        # 通用工具函数
│   │
│   ├── infra/               # 基础设施层
│   │   ├── __init__.py
│   │   ├── config/          # 配置管理
│   │   │   ├── __init__.py
│   │   │   └── config.py    # Settings类（数据库配置、应用配置）
│   │   ├── db/              # 数据库相关
│   │   │   ├── __init__.py
│   │   │   ├── database.py  # 数据库连接、会话管理
│   │   │   └── models/      # 数据库模型（SQLModel）
│   │   │       ├── __init__.py
│   │   │       └── example.py
│   │   ├── redis/           # Redis相关（预留）
│   │   │   └── __init__.py
│   │   └── s3/              # S3相关（预留）
│   │       └── __init__.py
│   │
│   ├── routers/             # 路由层（API端点）
│   │   └── api/
│   │       ├── __init__.py  # 路由注册
│   │       └── examples.py  # 示例路由端点
│   │
│   ├── services/            # 业务逻辑层
│   │   ├── __init__.py
│   │   └── example_service.py
│   │
│   ├── repositories/        # 数据访问层（Repository模式）
│   │   ├── __init__.py
│   │   └── example_repository.py
│   │
│   └── schemas/             # 请求/响应Schema层（Pydantic模型）
│       ├── __init__.py
│       └── example.py
│
├── .env                     # 环境变量配置（可选）
├── pyproject.toml           # 项目配置和依赖
├── uv.lock                  # 依赖锁定文件
├── run.sh                   # 启动脚本
└── README.md
```

## 技术栈

- **FastAPI 0.128.0** - 现代、快速的Web框架
- **SQLModel** - 基于SQLAlchemy和Pydantic的ORM
- **asyncmy** - MySQL异步驱动
- **uv** - 快速Python包管理器
- **Uvicorn** - ASGI服务器

## 快速开始

### 1. 安装依赖

```bash
uv sync
```

### 2. 配置环境变量

编辑 `.env` 文件，配置数据库连接信息：

```env
DB_HOST=your_host
DB_PORT=3306
DB_USER=your_user
DB_PASSWORD=your_password
DB_NAME=your_database
```

### 3. 运行服务

```bash
# 方式1: 使用启动脚本
./run.sh

# 方式2: 使用uv运行
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8080
```

### 4. 访问API文档

**注意：所有API路由都使用 `/astrolabe` 前缀**

- Swagger UI: http://localhost:8080/astrolabe/docs
- ReDoc: http://localhost:8080/astrolabe/redoc
- 健康检查: http://localhost:8080/astrolabe/health

## 架构说明

### 分层架构

1. **Routers层** (`app/routers/api/`)
   - 处理HTTP请求/响应
   - 参数验证
   - 调用Services层
   - 所有路由统一使用 `/astrolabe` 前缀

2. **Services层** (`app/services/`)
   - 业务逻辑处理
   - 可调用多个Repository
   - 事务管理

3. **Repositories层** (`app/repositories/`)
   - 数据库CRUD操作封装
   - SQL查询封装
   - 数据访问逻辑隔离

4. **Models层** (`app/infra/db/models/`)
   - SQLModel模型定义
   - 数据库表结构

5. **Schemas层** (`app/schemas/`)
   - 请求/响应模型（Pydantic）
   - 与数据库模型隔离
   - 支持Create、Update、Response等不同场景

### 核心功能模块

1. **Core模块** (`app/core/`)

   **用途说明**：Core模块主要用于存放框架类或可重复使用的逻辑，这些组件通常在整个应用中被广泛使用，不依赖于具体的业务逻辑。

   - **异常处理** (`exceptions.py`): 统一的异常处理机制
     - `AppException`: 应用基础异常类，可被继承用于自定义业务异常
     - HTTP异常、验证异常、应用异常的统一处理器
     - 提供统一的异常响应格式

   - **中间件** (`middleware.py`): 请求上下文管理
     - `RequestContextMiddleware`: 请求上下文中间件
     - 自动生成/传递 `X-Request-ID`（支持客户端传入或自动生成）
     - 记录请求处理耗时 `X-Process-Time`
     - `get_request_id()`: 工具函数，用于在应用其他位置获取当前请求ID

   **设计原则**：
   - 放置框架级别的组件（如中间件、异常处理器）
   - 放置可被多个模块复用的通用逻辑
   - 不包含具体的业务逻辑
   - 保持模块的独立性和可测试性

2. **Utils模块** (`app/utils/`)

   **用途说明**：Utils模块用于存放通用的工具函数和辅助方法，这些函数通常是纯函数，不依赖外部状态。

   - **通用工具** (`common.py`): 提供常用的工具函数
     - 日期时间格式化
     - 字典安全访问
     - 其他通用辅助函数

   **设计原则**：
   - 放置纯函数工具（无副作用）
   - 函数应该是通用的、可复用的
   - 不依赖业务上下文
   - 便于单元测试

3. **基础设施层** (`app/infra/`)
   - **配置管理** (`config/config.py`): 使用 `pydantic-settings` 管理配置
   - **数据库** (`db/database.py`): 异步数据库引擎和会话管理
   - **Redis** (`redis/`): 预留模块
   - **S3** (`s3/`): 预留模块

4. **应用入口** (`app/main.py`)
   - 生命周期管理（启动时初始化数据库，关闭时清理资源）
   - 统一异常处理注册
   - 中间件注册
   - 路由统一前缀管理

### 使用示例

项目包含一个完整的示例（Example），展示了各层如何协作：

- `app/infra/db/models/example.py` - 数据库模型（SQLModel）
- `app/schemas/example.py` - API Schema（Create、Update、Response）
- `app/repositories/example_repository.py` - 数据访问（Repository模式）
- `app/services/example_service.py` - 业务逻辑
- `app/routers/api/examples.py` - API端点

## 开发指南

### 添加新的功能模块

1. 在 `app/infra/db/models/` 中定义数据库模型（SQLModel）
2. 在 `app/schemas/` 中定义请求/响应模型（Pydantic）
3. 在 `app/repositories/` 中创建Repository类（数据访问）
4. 在 `app/services/` 中创建Service类（业务逻辑）
5. 在 `app/routers/api/` 中创建路由端点
6. 在 `app/routers/api/__init__.py` 中注册路由

### 使用Core和Utils模块

**Core模块使用场景**：
- 需要添加新的中间件（如认证、日志、限流等）
- 需要定义新的异常类型或异常处理器
- 需要添加框架级别的通用组件

**Utils模块使用场景**：
- 需要添加通用的工具函数（如字符串处理、日期处理、数据转换等）
- 需要添加纯函数的辅助方法
- 需要添加可复用的计算逻辑

**示例**：
```python
# 使用Core模块的异常处理
from app.core.exceptions import AppException

class CustomBusinessException(AppException):
    def __init__(self, message: str):
        super().__init__(message, status_code=400)

# 使用Core模块的请求ID
from app.core import get_request_id
from fastapi import Request

def some_function(request: Request):
    request_id = get_request_id(request)
    # 使用request_id进行日志记录等

# 使用Utils模块的工具函数
from app.utils.common import format_datetime, safe_get

formatted_time = format_datetime(datetime.now())
value = safe_get(data_dict, "key1", "key2", default="default_value")
```

### 配置说明

配置通过 `app/infra/config/config.py` 中的 `Settings` 类管理，支持：

- 从环境变量读取配置
- 从 `.env` 文件读取配置（如果存在）
- 自动构建数据库连接URL

配置项包括：
- `db_host`, `db_port`, `db_user`, `db_password`, `db_name`, `db_charset` - 数据库配置
- `app_name` - 应用名称
- `debug` - 调试模式

## 注意事项
- fast api中需要注意异步方法的使用，不要出现异步和同步方法混合使用的情况
- Schema层与Model层分离，保证API与数据库的解耦
- 所有API路由测试时不需要添加 `/astrolabe` 前缀，该前缀在alb添加
- 请求会自动生成 `X-Request-ID`，用于请求追踪
- 使用Repository模式封装数据访问，便于测试和维护
