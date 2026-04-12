# AI Image Proxy

统一图像生成 API 代理服务，将阿里云 DashScope 和火山引擎的图像生成 API 转换为 OpenAI 兼容格式。

**核心价值**：一个服务端口，多家 AI 图像生成 API，OpenAI 兼容格式，开箱即用。

---

## 目录

- [功能特性](#功能特性)
- [支持的模型](#支持的模型)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [API 文档](#api-文档)
- [部署方式](#部署方式)
- [开发指南](#开发指南)
- [常见问题](#常见问题)

---

## 功能特性

- **统一 API 格式**：将多家 AI 图像生成服务转换为 OpenAI 兼容格式
- **多服务商支持**：阿里云 DashScope、火山引擎 Ark
- **模型路由**：通过前缀自动路由到对应服务商
- **同步/异步支持**：自动处理同步和异步生成模式
- **跨平台部署**：支持直接运行、Docker、systemd 服务

---

## 支持的模型

### 阿里云 DashScope

| 模型名称 | 说明 | 默认尺寸 | 模式 |
|---------|------|---------|------|
| `wan2.7-image-pro` | 万相 2.7 专业版，支持 4K 高清输出 | 2048×2048 | 同步 |
| `wan2.7-image` | 万相 2.7 标准版 | 1280×1280 | 同步 |
| `wan2.6-t2i` | 万相 2.6 文生图 | 1280×1280 | 同步 |
| `wan2.6-image` | 万相 2.6 图像生成 | 1280×1280 | 异步 |
| `qwen-image-2.0-pro` | 通义万相 2.0 专业版 | 2048×2048 | 同步 |
| `qwen-image` | 通义万相标准版 | 1024×1024 | 同步 |
| `z-image-turbo` | Z-Image 快速版 | 1024×1536 | 同步 |
| `wan2.5-t2i-preview` | 万相 2.5 预览版 | 1280×1280 | 异步 |
| `wan2.2-t2i-flash` | 万相 2.2 快速版 | 1024×1024 | 异步 |

### 火山引擎 Volcengine

| 模型名称 | 别名 | 默认尺寸 |
|---------|------|---------|
| `doubao-seedream-5-0-260128` | seedream-5 | 2048×2048 |
| `doubao-seedream-4-5-251128` | seedream-4.5 | 2048×2048 |
| `doubao-seedream-4-0-250828` | seedream-4 | 2048×2048 |
| `doubao-seedream-3-0-t2i-250415` | seedream-3 | 2048×2048 |

### API 调用模型名称对照表

在 API 请求中，需要使用带前缀的完整模型名称：

| 服务商 | 原始模型名称 | API 调用名称 |
|-------|-------------|-------------|
| DashScope | `wan2.7-image-pro` | `dashscope-wan2.7-image-pro` |
| DashScope | `wan2.7-image` | `dashscope-wan2.7-image` |
| DashScope | `wan2.6-t2i` | `dashscope-wan2.6-t2i` |
| DashScope | `wan2.6-image` | `dashscope-wan2.6-image` |
| DashScope | `qwen-image-2.0-pro` | `dashscope-qwen-image-2.0-pro` |
| DashScope | `qwen-image` | `dashscope-qwen-image` |
| DashScope | `z-image-turbo` | `dashscope-z-image-turbo` |
| DashScope | `wan2.5-t2i-preview` | `dashscope-wan2.5-t2i-preview` |
| DashScope | `wan2.2-t2i-flash` | `dashscope-wan2.2-t2i-flash` |
| Volcengine | `doubao-seedream-5-0-260128` | `volcengine-doubao-seedream-5-0-260128` |
| Volcengine | `doubao-seedream-4-5-251128` | `volcengine-doubao-seedream-4-5-251128` |
| Volcengine | `doubao-seedream-4-0-250828` | `volcengine-doubao-seedream-4-0-250828` |
| Volcengine | `doubao-seedream-3-0-t2i-250415` | `volcengine-doubao-seedream-3-0-t2i-250415` |

---

## 快速开始

### 环境要求

- Python 3.11+
- pip 包管理器

### 安装步骤

1. **克隆仓库**

```bash
git clone https://github.com/siguozhe/ai-image-proxy.git
cd ai-image-proxy
```

2. **安装依赖**

```bash
pip install -r requirements.txt
```

3. **配置 API 密钥**

```bash
# 复制配置模板
cp config.example.yaml config.yaml

# 设置环境变量（推荐）
export DASHSCOPE_API_KEY="your_dashscope_api_key"
export ARK_API_KEY="your_volcengine_ark_api_key"
```

或在 `config.yaml` 中直接配置（不推荐提交到版本控制）。

4. **启动服务**

```bash
# 开发模式
python -m ai_image_proxy.app

# 生产模式（使用 gunicorn）
gunicorn --bind 0.0.0.0:7888 --workers 2 ai_image_proxy.app:app
```

5. **测试服务**

```bash
# 健康检查
curl http://localhost:7888/health

# 查看可用模型
curl http://localhost:7888/v1/models
```

---

## 配置说明

### 配置文件结构

配置文件 `config.yaml` 包含以下部分：

```yaml
server:
  host: "0.0.0.0"    # 监听地址
  port: 7888         # 服务端口
  debug: false       # 调试模式
  cors: true         # 启用 CORS

providers:
  dashscope:
    enabled: true
    prefix: "dashscope-"           # 模型前缀
    api_key: "${DASHSCOPE_API_KEY}" # 环境变量引用
    base_url: "https://dashscope.aliyuncs.com"
    timeout: 120
    models:
      - name: "wan2.7-image-pro"
        max_images: 4
        default_size: "2048*2048"
        sync: true

logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

### 环境变量

| 变量名 | 说明 | 获取方式 |
|-------|------|---------|
| `DASHSCOPE_API_KEY` | 阿里云 DashScope API 密钥 | [控制台](https://dashscope.console.aliyun.com/) |
| `ARK_API_KEY` | 火山引擎 Ark API 密钥 | [控制台](https://console.volcengine.com/ark) |

### 模型配置参数

| 参数 | 类型 | 说明 |
|-----|------|------|
| `name` | string | 模型名称（服务商原始名称） |
| `alias` | string | 可选别名 |
| `max_images` | int | 单次最大生成数量 |
| `default_size` | string | 默认图像尺寸 |
| `sync` | bool | 是否同步模式（默认 false） |

---

## API 文档

### 基础 URL

```
http://localhost:7888
```

### 端点列表

| 方法 | 端点 | 说明 |
|-----|------|------|
| GET | `/health` | 健康检查 |
| GET | `/v1/models` | 列出可用模型 |
| POST | `/v1/images/generations` | 图像生成 |
| POST | `/v1/chat/completions` | 聊天式图像生成 |
| GET | `/v1/tasks/{task_id}` | 查询异步任务状态 |

### 示例请求

#### 1. 健康检查

```bash
curl http://localhost:7888/health
```

响应：
```json
{"status": "ok"}
```

#### 2. 列出模型

```bash
curl http://localhost:7888/v1/models
```

响应：
```json
{
  "object": "list",
  "data": [
    {
      "id": "dashscope-wan2.7-image-pro",
      "object": "model",
      "owned_by": "dashscope"
    }
  ]
}
```

#### 3. 图像生成

```bash
curl http://localhost:7888/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dashscope-wan2.7-image-pro",
    "prompt": "一只可爱的猫咪在阳光下打盹",
    "n": 1,
    "size": "2048x2048",
    "response_format": "b64_json"
  }'
```

响应：
```json
{
  "created": 1712345678,
  "data": [
    {
      "b64_json": "iVBORw0KGgoAAAANS..."
    }
  ]
}
```

#### 4. 聊天式图像生成

```bash
curl http://localhost:7888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "volcengine-doubao-seedream-5-0-260128",
    "messages": [
      {"role": "user", "content": "生成一张未来城市的科幻场景"}
    ]
  }'
```

响应：
```json
{
  "id": "chatcmpl-1712345678",
  "object": "chat.completion",
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "Generated 1 image(s)",
      "images": [{
        "type": "image_url",
        "image_url": {
          "url": "data:image/png;base64,iVBORw0KGgo..."
        }
      }]
    }
  }]
}
```

#### 5. 查询异步任务

```bash
curl http://localhost:7888/v1/tasks/task_abc123
```

响应：
```json
{
  "id": "task_abc123",
  "status": "succeeded",
  "data": [
    {"b64_json": "iVBORw0KGgoAAAANS..."}
  ]
}
```

### 请求参数详解

#### `/v1/images/generations`

| 参数 | 类型 | 必填 | 说明 |
|-----|------|-----|------|
| `model` | string | 是 | 模型名称（含前缀） |
| `prompt` | string | 是 | 图像描述提示词 |
| `n` | int | 否 | 生成数量（默认 1，最大 4） |
| `size` | string | 否 | 图像尺寸，如 "1024x1024" |
| `response_format` | string | 否 | 响应格式：`b64_json` 或 `url` |
| `negative_prompt` | string | 否 | 负向提示词 |
| `seed` | int | 否 | 随机种子 |
| `quality` | string | 否 | 图像质量 |
| `style` | string | 否 | 图像风格 |

---

## 部署方式

### 方式一：直接运行

```bash
# 安装依赖
pip install -r requirements.txt

# 设置环境变量
export DASHSCOPE_API_KEY="your_key"
export ARK_API_KEY="your_key"

# 启动服务
python -m ai_image_proxy.app
```

### 方式二：systemd 服务（Linux）

适合服务器环境，支持开机自启。

1. **运行安装脚本**

```bash
chmod +x install-service.sh
./install-service.sh
```

2. **配置 API 密钥**

```bash
# 编辑环境变量文件
nano ~/.config/environment.d/ai-image-proxy.conf

# 取消注释并填写密钥
DASHSCOPE_API_KEY=your_dashscope_api_key
ARK_API_KEY=your_volcengine_ark_api_key
```

3. **启动服务**

```bash
# 立即启动
systemctl --user start ai-image-proxy

# 查看状态
systemctl --user status ai-image-proxy

# 查看日志
journalctl --user -u ai-image-proxy -f
```

### 方式三：Docker

```dockerfile
# Dockerfile 示例
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV DASHSCOPE_API_KEY=""
ENV ARK_API_KEY=""

EXPOSE 7888
CMD ["gunicorn", "--bind", "0.0.0.0:7888", "ai_image_proxy.app:app"]
```

```bash
# 构建镜像
docker build -t ai-image-proxy .

# 运行容器
docker run -d \
  -p 7888:7888 \
  -e DASHSCOPE_API_KEY=your_key \
  -e ARK_API_KEY=your_key \
  ai-image-proxy
```

---

## 开发指南

### 项目结构

```
ai-image-proxy/
├── ai_image_proxy/
│   ├── __init__.py
│   ├── app.py              # Flask 应用入口
│   ├── config.py           # 配置管理
│   ├── normalizer.py       # OpenAI 响应规范化
│   ├── registry.py         # 服务商注册表
│   └── adapters/
│       ├── base.py         # 适配器基类
│       ├── dashscope.py    # DashScope 适配器
│       └── volcengine.py   # Volcengine 适配器
├── tests/                  # 测试文件
├── config.yaml             # 配置文件
├── config.example.yaml     # 配置模板
├── requirements.txt        # 依赖列表
├── install-service.sh      # systemd 安装脚本
└── ai-image-proxy.service  # systemd 服务文件
```

### 添加新服务商

1. 创建适配器类，继承 `BaseAdapter`：

```python
# ai_image_proxy/adapters/newprovider.py
from .base import BaseAdapter, ImageGenerationRequest, ImageGenerationResponse

class NewProviderAdapter(BaseAdapter):
    @property
    def provider_name(self) -> str:
        return "newprovider"
    
    def generate_image(self, request: ImageGenerationRequest) -> ImageGenerationResponse:
        # 实现图像生成逻辑
        pass
    
    def get_supported_models(self) -> dict:
        return {"model-name": {...}}
```

2. 在 `config.yaml` 中添加配置：

```yaml
providers:
  newprovider:
    enabled: true
    prefix: "newprovider-"
    api_key: "${NEWPROVIDER_API_KEY}"
    models:
      - name: "model-name"
        max_images: 4
```

3. 在 `app.py` 中注册适配器：

```python
from .adapters.newprovider import NewProviderAdapter

if provider_name == "newprovider":
    adapter = NewProviderAdapter(provider_config)
    _registry.register(adapter, prefix=prefix)
```

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试
pytest tests/test_dashscope_adapter.py

# 带覆盖率报告
pytest --cov=ai_image_proxy
```

---

## 常见问题

### Q: 如何获取 API 密钥？

- **DashScope**: 访问 [阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/)，创建 API Key
- **Volcengine**: 访问 [火山引擎方舟控制台](https://console.volcengine.com/ark)，创建 API Key

### Q: 模型名称前缀有什么作用？

前缀用于路由请求到正确的服务商。例如：
- `dashscope-wan2.7-image-pro` → 路由到 DashScope
- `volcengine-seedream-5` → 路由到 Volcengine

### Q: 同步和异步模式有什么区别？

- **同步模式**：请求后立即返回图像结果，适合快速生成
- **异步模式**：先返回任务 ID，需要轮询获取结果，适合大批量生成

服务会自动处理这两种模式，用户无需关心底层差异。

### Q: 如何调整图像尺寸？

在请求中指定 `size` 参数：

```json
{
  "model": "dashscope-wan2.7-image-pro",
  "prompt": "...",
  "size": "2048x2048"
}
```

支持的尺寸因模型而异，请参考模型文档。

### Q: 服务启动失败怎么办？

1. 检查 API 密钥是否正确配置
2. 检查端口是否被占用：`lsof -i :7888`
3. 查看日志：`journalctl --user -u ai-image-proxy`

### Q: 如何在生产环境中部署？

推荐使用 gunicorn + systemd 的方式：
- gunicorn 提供多进程、多线程支持
- systemd 提供自动重启、日志管理

---

## 许可证

MIT License

---

## 贡献

欢迎提交 Issue 和 Pull Request。

---

## 联系方式

- GitHub: [https://github.com/siguozhe/ai-image-proxy](https://github.com/siguozhe/ai-image-proxy)
