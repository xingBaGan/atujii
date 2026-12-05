# Atujii v2 — Agent-First Multimodal Asset Engine

**Edge-Node + Central-Registry（云边协同）· Zero-UI Rust Core · Native MCP (`rmcp`)**

Atujii v2 专为 **AI 视频生成 Agent**（Claude / Cursor / Antigravity / OpenClaw / ComfyUI）打造：通过统一的多模态语义空间（**SigLIP 2 NaFlex ONNX** + **SQLite WAL/FTS5/`sqlite-vec`**），让 Agent 用极低 Token 开销一次检索图片、视频镜头与 3D 模型，并按需在边缘节点无损抽取精确帧、视频参考切片或 3D Depth/Wireframe 控制图。

详见完整架构与五阶段路线图：[architecture_and_roadmap.md](./architecture_and_roadmap.md)。

---

## 核心特性（Phase 1 – Phase 3 已就绪）

- **纯跨平台 Rust Workspace**：同一套代码同时支持 **Windows GPU 算力主机**、**macOS Apple Silicon** 与 **Linux `amd64/arm64` NAS Docker**；所有入库相对路径统一规范化为 POSIX `/` 格式。
- **Tauri v2 超薄跨平台客户端（`apps/desktop`）**：单机启动自动内嵌 `atujii-node`，一键切换「本机内嵌 / 个人 NAS / 中心共享池」；内置 60fps 虚拟化素材瀑布流、主色/标签/评分/共享策略筛选、视频镜头时间轴与 4×3 Contact Sheet 抽帧、3D 四视图与 RGB/Depth/Wireframe/Normal 渲染、目录共享策略面板、Agent 选材血缘历史、旧版 `images.json` 一键迁移，以及基于 `tauri-plugin-drag` 的原生拖出到剪映 / PR / Blender / ComfyUI。
- **7×24 实时监听自动入库（`notify`）**：自动感知目录新增/修改/删除事件（Windows `ReadDirectoryChangesW` / macOS `FSEvents` / Linux `inotify`），防抖后自动 BLAKE3 增量入库或级联清理索引。
- **本地纯免费优先 + 可插拔深度视频理解**：内嵌静态编译 `sqlite-vec` + SQLite WAL/FTS5（中英文混合精确短语检索）+ 本地 **SigLIP 2 NaFlex ONNX**（`ort` 动态加载，Windows 自动优先 `CUDA → DirectML → CPU`，无 PyTorch 依赖）。按需可启用 **VLM 镜头描述**（本地 Ollama / Qwen-VL / vLLM / Gemini）与 **ASR 语音字幕时间码对齐**（`whisper.cpp` / `faster-whisper` / OpenAI Whisper），均默认关闭。
- **多设备零拷贝互通 & HTTP 206 流媒体**：支持按 `client_id`/`client_os` 解析 SMB 零拷贝路径（如 `Z:\NAS\...` 或 `/Volumes/NAS/...`），并提供无内存缓冲的 HTTP `206 Partial Content` 字节范围代理流与可选 `blender-worker`（`.blend` 骨骼/动画深度解析 + Normal 通道渲染）。
- **Day 1 多人中心化预埋**：数据库首日内置 `nodes`、`spaces`、`assets`（UUIDv7 + BLAKE3 + `owner_id`/`space_id`/`visibility`/`license`/`sync_rev`）、`video_shots`、`model_views`、`asset_lineage`、`jobs` 与 `fts_assets`；`VectorStore` Trait 强制校验 `embedding_model_id`（默认锁定 `siglip2-base-patch16-naflex-v1` / 768 维），未来无缝对接云端 Qdrant + `atujii-registry`。
- **9 大 Agent-First MCP 工具**（官方 `rmcp` 同时支持 Streamable HTTP `/mcp` 与 `stdio`）：
  `search_assets`、`search_similar`、`get_asset_detail`、`inspect_video_frames`、`inspect_3d_views`、`extract_frame`、`extract_clip`、`render_3d_pass`、`ingest_generated`。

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
- `GET /api/v1/assets/{id}/paths?client_id=&client_os=`：多设备 SMB 零拷贝路径映射 + HTTP 206 流地址
- `GET /api/v1/assets/{id}/stream`：HTTP `206 Partial Content` 字节范围代理流（适合远程/跨网视频拖动播放）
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

## Tauri v2 超薄桌面客户端（Phase 3）

```bash
cd apps/desktop
pnpm install

# 方式 A：纯浏览器预览前端（连接本机或 NAS 已运行的 atujii-node）
pnpm dev

# 方式 B：启动 Tauri v2 原生桌面端（自动内嵌 atujii-node + 原生拖出到剪映/PR/Blender）
cargo install tauri-cli --version "^2"   # 首次安装
cargo tauri dev
```

旧版 Electron `images.json` 也可以直接通过 CLI 一键迁移：
```bash
cargo run --release -p atujii-node -- migrate-legacy --file /path/to/images.json --root /path/to/media
```

---

## 开发与测试

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
