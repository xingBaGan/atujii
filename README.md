# Atujii v2 — Agent-First Multimodal Asset Engine

**Edge-Node + Central-Registry（云边协同）· Zero-UI Rust Core · Native MCP (`rmcp`)**

Atujii v2 专为 **AI 视频生成 Agent**（Claude / Cursor / Antigravity / OpenClaw / ComfyUI）打造：通过统一的多模态语义空间（**SigLIP 2 NaFlex ONNX** + **SQLite WAL/FTS5/`sqlite-vec`**），让 Agent 用极低 Token 开销一次检索图片、视频镜头与 3D 模型，并按需在边缘节点无损抽取精确帧、视频参考切片或 3D Depth/Wireframe 控制图。

详见完整架构与五阶段路线图：[architecture_and_roadmap.md](./architecture_and_roadmap.md)。

---

## 核心特性（Phase 1 已就绪）

- **纯跨平台 Rust Workspace**：同一套代码同时支持 **Windows GPU 算力主机**、**macOS Apple Silicon** 与 **Linux `amd64/arm64` NAS Docker**；所有入库相对路径统一规范化为 POSIX `/` 格式。
- **本地纯免费优先**：内嵌静态编译 `sqlite-vec` + SQLite WAL/FTS5（支持中英文混合精确短语检索）+ 本地 **SigLIP 2 NaFlex ONNX**（`ort` 动态加载，Windows 自动优先 `CUDA → DirectML → CPU`，无 PyTorch 依赖）。可选 Gemini API 兜底默认严格关闭。
- **Day 1 多人中心化预埋**：数据库首日内置 `nodes`、`spaces`、`assets`（UUIDv7 + BLAKE3 + `owner_id`/`space_id`/`visibility`/`license`/`sync_rev`）、`video_shots`、`model_views`、`asset_lineage`、`jobs` 与 `fts_assets`；`VectorStore` Trait 强制校验 `embedding_model_id`（默认锁定 `siglip2-base-patch16-naflex-v1` / 768 维），未来无缝对接云端 Qdrant + `atujii-registry`。
- **8 大 Agent-First MCP 工具**（官方 `rmcp` 同时支持 Streamable HTTP `/mcp` 与 `stdio`）：
  `search_assets`、`search_similar`、`get_asset_detail`、`inspect_video_frames`、`inspect_3d_views`、`extract_frame`、`extract_clip`、`render_3d_pass`。

---

## 快速开始

### 1. 安装外部工具

**Windows GPU 算力主机（PowerShell）：**
```powershell
winget install Rustlang.Rustup
winget install Gyan.FFmpeg
winget install F3D.F3D
# 可选：winget install BlenderFoundation.Blender
```

**macOS（Homebrew）：**
```zsh
brew install ffmpeg
brew install --cask f3d
```

### 2. 下载 SigLIP 2 NaFlex ONNX 权重与 ONNX Runtime（可选，未下载时自动降级为 FTS5 全文检索）

**Windows（PowerShell）：**
```powershell
# 如在国内网络环境，可先指定镜像：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
.\scripts\setup-models.ps1 -Quant fp16 -Runtime gpu
```

**macOS / Linux：**
```bash
# 如在国内网络环境：HF_ENDPOINT=https://hf-mirror.com ./scripts/setup-models.sh
./scripts/setup-models.sh --quant fp16
```

### 3. 初始化配置并自检

```bash
cp config.example.toml config.toml
# 编辑 config.toml，添加 [[storage.watch_roots]]（Windows 路径可写 D:/MediaAssets）

cargo run --release -p atujii-node -- doctor
```

### 4. 增量扫描入库 & 启动边缘节点

```bash
# 扫描目录并立即执行队列中的视频切分 / 3D 四视图 / SigLIP 2 向量化任务
cargo run --release -p atujii-node -- scan --process-jobs

# 启动 HTTP + Streamable HTTP MCP (/mcp) + 后台持久任务 Worker
cargo run --release -p atujii-node -- serve
```

常用接口：
- `GET /health`：健康检查（含 `sqlite-vec` 版本与 SigLIP 2 就绪状态）
- `GET /api/v1/node`：本机节点能力与监听目录
- `POST /api/v1/scan`：触发增量扫描
- `GET /api/v1/jobs`：查看持久化异步任务队列状态
- `GET /files/cache/{*path}`：交付抽取的原帧 PNG、Contact Sheet、参考切片与 3D 控制图
- `POST/GET /mcp`：Streamable HTTP MCP 服务端点（若配置了 `bearer_token`，需带 `Authorization: Bearer <token>`）

---

## 接入 AI Agent（MCP 配置示例）

### 方式 A：Streamable HTTP（推荐，局域网 / NAS / Windows 主力机通用）
```json
{
  "mcpServers": {
    "atujii": {
      "url": "http://127.0.0.1:8787/mcp",
      "headers": {
        "Authorization": "Bearer replace-with-strong-secret"
      }
    }
  }
}
```
*(若 `config.toml` 未设置 `bearer_token`，可省略 `headers`。)*

### 方式 B：本机 `stdio` 模式
```json
{
  "mcpServers": {
    "atujii-local": {
      "command": "/path/to/atujii-node",
      "args": ["--config", "/path/to/config.toml", "stdio"]
    }
  }
}
```

---

## NAS Docker 部署（`linux/amd64` & `linux/arm64`）

```bash
cp config.example.toml config.toml
# 在 config.toml 中把 db_path 设为 "/data/atujii.db"，cache_dir 设为 "/cache"，
# onnx_model_dir 设为 "/models/siglip2-base-patch16-naflex-v1"，
# watch_roots.path 设为 "/media"

ATUJII_MEDIA_DIR=/path/to/your/nas/media docker compose -f docker/docker-compose.yml up -d --build
```

---

## 开发与测试

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
