# Astrolabe Server – Project Conventions

## API 鉴权分组约定

新增或调整接口时，按以下规则挂到对应路由分组（见 `app/routers/api/__init__.py`）：

| 鉴权方式 | 分组变量 | 适用场景 |
|----------|----------|----------|
| **需要 Token** | `token_required_api_router` | SDK / 开放 API 调用的接口（Bearer Token 鉴权） |
| **需要 Cookie** | `cookie_required_api_router` | 与登录态相关的 auth 接口（从 Cookie 解析用户） |
| **免认证** | `no_auth_api_router` | 其余接口（如门户、下拉选项、同步状态查询等） |

**约定**：frameworks、experiments、datasets 的 Web 页面均在用户登录后进入，前端已做访问控制，对应接口暂时统一做成免认证（挂在 no_auth），由前端登录态保证；若后续有 SDK/开放 API 调用需求，再单独加 token_required 路由。

### 实现要点

- Token 鉴权：路由挂到带 `require_bearer_auth` 依赖的分组，或该分组下的子 router（如 `datasets.token_required_api_router`）。
- Cookie 鉴权：路由挂到 `cookie_required_api_router` 下的模块（如 `auth.router`），在端点内使用 `Depends(get_requestor_from_cookie)`。
- 免认证：路由挂到 `no_auth_api_router` 或对应模块的 `no_auth_*` router，不要加 Bearer 或 Cookie 依赖。

命名时使用 **no_auth_*** / **token_required_***，不要使用 public / protected。
