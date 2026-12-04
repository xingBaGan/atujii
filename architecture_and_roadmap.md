# Agent-First 多模态视频素材引擎：架构决策与实施路线图

> [!IMPORTANT]
> **核心架构定调：Edge-Node + Central-Registry（云边协同）· Agent-First · Thin Tauri Client**
> 不重造“人类桌面素材管理器（Serpent 路线）”，而是构建一套**面向 AI 视频生成 Agent 的多模态资产检索与边缘交付网络**——单机/个人 NAS 开箱即用，后期可无缝把成百上千人的个人电脑/NAS 接入同一个**中心化聚合查询服务**，做到「**原片留在各自设备、索引与向量汇入中心、按需边缘抽帧/渲染交付**」。

---

## 1. 关键技术调研与「多人中心化互联」可行性评估

### 1.1 把许多人的资源连成“中心化查询服务”可行吗？

**结论：完全可行，而且在“面向 AI 生成视频”的场景下，比传统网盘/图库模式更具压倒性成本优势！**

采用 **「中心轻索引（Control Plane） + 边缘存原片与算力（Edge Data Plane）」** 模式，算一笔真实的工程账：

- **存储与流量成本极低（中心绝不存原片！）**：
  - 假设接入 **200 名创作者**，共 **50 万条素材**（图/视频/3D），产出 **200 万条镜头/视角向量**。
  - 若上传原片：体积动辄 **500 TB+**，云存储与出站流量费直接击穿商业模型。
  - 若采用本架构：中心只存 **元数据 + INT8 量化向量（~1.5 GB）+ 极轻缩略图（WebP ~15KB，共 ~7.5 GB，可放免出站费的对象存储如 Cloudflare R2）**——**一台 4C 8G 云服务器即可支撑百万级跨模态毫秒检索！**
- **边缘计算天然契合“按需抽帧/3D 渲染”**：
  - Agent 从中心搜到某位创作者 NAS 上一条 4GB 的 4K 视频第 `00:12.400` 帧时，**不需要把 4GB 视频传到中心**！
  - 中心通过反向长连接给该用户的边缘节点发一条指令 → 边缘节点本地用 FFmpeg 抽出那一帧（500KB PNG）或用 F3D 渲染指定角度深度图（300KB PNG）→ 直接通过临时签名链接交付给调用方 Agent。
- **必须从 Day 1 规避的 4 个核心前提**：
  1. **向量空间严格对齐（Model Contract）**：所有接入中心网络的边缘节点必须使用同一版标准 Embedding 模型合约（如 `siglip2-base-patch16-naflex-v1`）生成归一化向量（或将极轻关键帧交由中心/公共算力节点代算），否则跨人检索无法对齐。
  2. **无公网 IP / NAT 穿透**：家庭宽带和 NAS 大多无公网 IPv4。采用**边缘节点主动向中心建立反向加密长连接（WebSocket / QUIC）**，零路由器配置即可响应抽帧指令；大文件传输支持 P2P 直连（iroh/QUIC 打洞）降级到限时对象存储中转。
  3. **隐私与商用版权隔离**：必须从 Day 1 的数据表预埋 `owner_id`、`space_id`（私域团队/好友圈/公开池）、`visibility`（私有/团队/公开）与 `license`（CC0 / CC-BY / 商用授权 / 仅自用），默认私有、显式勾选才上报中心，支持节点随时一键撤回索引。
  4. **合规边界**：聚焦**“私域团队协作 + 创作者原创/CC0/AIGC 合规素材联盟”**，按 Space 邀请制与版权标签严格管控，避免沦为侵权影视素材分发站。

### 1.2 核心技术选型决策（ADR）

在敲定架构前，已对 `dolag233/Serpent`、`chn-lee-yumi/MaterialSearch`、`pixeltable/pixeltable`、`f3d`、`rmcp`、`SigLIP 2` 与主流向量库做了源码及生态调研，最终锁定以下 7 项核心决策：

| 决策维度 | 最终选型 | 为什么这么选（避坑依据） |
| :--- | :--- | :--- |
| **整体架构** | **边缘节点 `atujii-node`（本机/NAS）+ 可选云端聚合中心 `atujii-registry` + Tauri v2 薄客户端** | Serpent 的 MCP 强绑桌面 GUI 且只监听 `127.0.0.1`、WebDAV 需要每台设备全量拷贝视频；云边分层架构同时满足“单人 NAS 私有化”和“多人互联中心查询”。 |
| **核心后端语言** | **Rust（`Axum` + `rmcp` + `SQLx`）+ 可插拔外部 Worker** | 1) 一套代码同时编译为 Tauri 内嵌核心、~30MB NAS Docker（`amd64/arm64`）与云端聚合中心；2) 官方 Rust MCP SDK **`rmcp`** 原生支持 Streamable HTTP 挂载 Axum；3) 边缘与云端共享同一套领域模型与 MCP 协议。 |
| **存储抽象（双引擎）** | **统一 `MetadataStore + VectorStore` Trait**：<br>• 边缘单机/NAS：**SQLite（WAL + FTS5）+ `sqlite-vec`**<br>• 云端多人中心：**PostgreSQL + Qdrant + R2/S3** | 1) 排除了 `Pixeltable`（内部强绑嵌入式 PostgreSQL + Python，对消费级 NAS 和桌面内嵌过重）；2) 边缘端零运维单文件，中心端可水平扩展至千万级多租户向量检索；3) **铁律**：绝不经 SMB 多机直连同一 SQLite，始终由进程独占读写。 |
| **多模态语义模型** | **SigLIP 2 ONNX**（强制统一向量合约）+ **可插拔 VLM / ASR API** | 1) 排除了老旧 `Chinese-CLIP`（英文弱、固定正方形裁切）；2) **SigLIP 2（NaFlex）** 原生中英多语 + 保留 `9:16` / `16:9` 原纵横比，且通过 ONNX Runtime（`ort`）无须 PyTorch；3) 深度镜头描述与 ASR 字幕接本地 Ollama/vLLM 或云端 API，彻底解耦 [requirements.txt](file:///Users/jzj/codes/image-management/requirements.txt) 的 `torch` 重依赖。 |
| **视频帧级理解** | **三层金字塔索引（镜头切分 + 自适应关键帧 + 按需拼图定帧）** | 排除了 Serpent（仅封面图向量）和 MaterialSearch（固定每 2 秒盲抽）。通过「场景切分 → 关键帧检索 → 按需边缘生成带时间戳 Contact Sheet 供 VLM 定帧 → 边缘无损抽原帧」，实现**毫秒召回 + 精确到帧 + 极省 Token 与带宽**。 |
| **3D 建模理解** | **F3D CLI（默认，CPU OSMesa / GPU EGL）+ 可选 Blender CLI Worker** | **`f3d`** 可在 CPU-only NAS Docker 下无头渲染 `.glb/.gltf/.fbx/.obj/.usd/.stl` 四视图，且**原生支持 `--display-depth` 深度图与 `--show-edges` 线框图**；`.blend` 与骨骼/动画深解析按需挂载 Blender Worker。 |
| **跨人互联通信** | **边缘反向长连接（WS/QUIC 隧道）+ 按需零拷贝/临时签名交付** | 无需用户配置公网 IP 或端口映射；小体量成果（原帧/3D深度图/短切片）边缘现算现传，大文件支持 P2P 直连（iroh/Tailscale）或签名中转。 |

---

## 2. 系统总体架构（云边协同，两级可独立运行）

```mermaid
flowchart TB
    subgraph Consumers["调用方：AI Agent 与超薄客户端"]
        A1["AI 视频生成 Agent (Claude / Cursor / OpenClaw / ComfyUI)"]
        C1["Tauri v2 超薄客户端 (macOS / Win / Linux / 移动端)"]
    end

    subgraph Central["atujii-registry 云端中心聚合服务 (多人互联层，可选启用)"]
        CMCP["中心统一 MCP & REST 网关 (多租户 Auth / Space ACL / 版权过滤)"]
        CGW["边缘隧道网关 (WS / QUIC 反向长连接 + 指令路由 + 在线心跳)"]
        CDB[("PostgreSQL (元数据/权限/计费) + Qdrant (千万级跨人向量)")]
        CR2[("对象存储 R2/S3 (极轻缩略图 + 临时抽帧/切片缓存)")]
    end

    subgraph EdgeA["用户 A 的边缘节点 atujii-node (个人 NAS Docker)"]
        EA_CORE["Axum + rmcp 本地服务 + SQLite(WAL+FTS5+vec)"]
        EA_W["本地工具: FFmpeg / F3D / SigLIP 2 ONNX / VLM API"]
        EA_DISK[("用户 A 本地/NAS 原片 (16TB，不出本地)")]
    end

    subgraph EdgeB["用户 B 的边缘节点 atujii-node (Windows GPU 主力机)"]
        EB_CORE["Axum + rmcp 本地服务 + SQLite"]
        EB_W["本地工具: FFmpeg / Blender / ComfyUI"]
        EB_DISK[("用户 B 本地 3D 与实拍素材")]
    end

    subgraph EdgeC["用户 C / 团队工作室节点 atujii-node"]
        EC_CORE["边缘节点服务 (仅同步公开/团队授权目录)"]
    end

    Consumers -->|"直连本机/自家 NAS MCP"| EA_CORE
    Consumers -->|"查询多人共享大池 MCP"| CMCP
    CMCP <--> CDB
    CMCP <--> CR2
    CMCP <--> CGW

    EA_CORE <-->|"主动建立反向长连接: 上报授权元数据+向量 / 接收按需抽帧指令"| CGW
    EB_CORE <-->|"反向长连接"| CGW
    EC_CORE <-->|"反向长连接"| CGW

    EA_CORE --- EA_W
    EA_CORE --- EA_DISK
    EB_CORE --- EB_W
    EB_CORE --- EB_DISK
```

> [!NOTE]
> **渐进演进优势**：
> - **Phase 1–3**：每个人的 `atujii-node` 本身就是一个完整的单机/家庭 NAS 引擎，完全离线独立可用。
> - **Phase 4**：在 `atujii-node` 设置里填入中心 `atujii-registry` 地址和 Token、勾选要共享的目录与授权协议，节点立刻成为中心资源查询网络的一部分——**底层代码与 MCP 协议 100% 复用，零推倒重写**。

---

## 3. 核心业务管线设计

### 3.1 统一语义空间：一次向量查询同时命中「图 + 视频帧 + 3D」

所有模态在入库后，其视觉代理全部编码进**同一个 SigLIP 2 向量空间**：
- **图片**：原图缩略图 → 1 条视觉向量 + EXIF/ComfyUI Prompt 元数据。
- **视频**：场景切分后的每个镜头抽 1~3 个自适应代表帧（dHash 去重）→ N 条带 `timestamp_ms` 的视觉向量 + 可选 VLM 镜头描述与 ASR 台词。
- **3D 模型**：`f3d` 无头渲染 4 个标准视角（正/侧/背/等轴测）→ 4 条带 `view_angle` 的视觉向量 + 几何/骨骼/动画结构元数据。

> [!TIP]
> 当 Agent 搜索 `"赛博朋克雨夜霓虹机甲，仰拍"` 时，**单次查询**即可同时返回：匹配的概念参考图、某条视频第 `00:14.200` 秒的镜头、以及一个 `.fbx` 机甲模型的等轴测渲染视角——彻底打通多模态选材。

### 3.2 视频“读懂 + 精准找帧”交互流（省 Token 渐进式披露）

```mermaid
sequenceDiagram
    participant Agent as AI 视频生成 Agent
    participant MCP as atujii-hub MCP
    participant FF as FFmpeg Worker

    Agent->>MCP: 1. search_assets("人物回头特写 电影感", types=["video_shot"])
    MCP-->>Agent: 返回 Top 5 候选镜头摘要 JSON (含 asset_id, start_ms, end_ms, 描述，极省 Token)

    Agent->>MCP: 2. inspect_video_frames(asset_id, 10200, 14800, grid="4x3")
    MCP->>FF: 动态抽取区间内 12 帧并叠加精确时间戳/帧号拼图
    FF-->>MCP: 1 张 1280x720 Contact Sheet WebP
    MCP-->>Agent: 返回拼图 (多模态模型一眼看清 12 个瞬间)

    Agent->>MCP: 3. extract_frame(asset_id, timestamp_ms=12400, format="png")
    MCP->>FF: 从 NAS/本地原片无损抽取 12400ms 原画质帧
    FF-->>MCP: 原图 PNG (本地路径映射 + HTTP 下载 URL)
    MCP-->>Agent: 交付原帧给 I2V (Seedance / 可灵 / ComfyUI) 作首帧
```

### 3.3 多人跨网互联与“边缘按需交付”流程

当用户 A 的 Agent 在中心网络里搜到用户 B 家 NAS 上的视频或 3D 模型时，系统按以下流程实现**零原片中心存储、毫秒检索、按需精准提取**：

```mermaid
sequenceDiagram
    participant AgentA as 用户 A 的视频生成 Agent
    participant Reg as atujii-registry (中心聚合服务)
    participant R2 as 临时对象缓存 (R2/S3)
    participant NodeB as 用户 B 的 NAS 边缘节点 (无公网 IP)

    Note over NodeB,Reg: 平时后台：仅增量同步已授权公开/团队资产的元数据 + SigLIP2 向量 + 15KB 缩略图
    AgentA->>Reg: 1. search_assets("赛博机甲雨夜", scope="team_or_public", online_only=true)
    Reg-->>AgentA: 毫秒级从 Qdrant 召回 Top 10 (含 owner, license, node_online 状态)

    AgentA->>Reg: 2. inspect_video_frames(asset_id_B, 10200, 14800) / render_3d_pass(model_B, "depth")
    Reg->>NodeB: 3. 经反向长连接下发 RPC 任务 (附带一次性的 R2 上传签名 URL)
    NodeB->>NodeB: 4. 本地 FFmpeg 抽帧拼图 或 F3D 渲染深度图 (不传原片！)
    NodeB->>R2: 5. 上传轻量成品 (300KB~1MB PNG, TTL 24h 自动过期)
    NodeB-->>Reg: 6. 返回完成回执
    Reg-->>AgentA: 7. 返回临时签名下载 URL (大文件可走 P2P 直连或限流中转)
```

- **同机/自家局域网优化**：若目标资产就在调用者自己的 NAS 上（已配置 SMB 映射如 `/Volumes/NAS` 或 `Z:\`），仍然走**本地原生路径零拷贝**，不绕云端。
- **离线容错**：若用户 B 的电脑/NAS 暂时关机，中心依然能查到其缩略图与元信息并标记 `node_status: "offline"`；Agent 可直接传 `online_only: true` 只搜当前在线、立即可提取原帧/3D 的节点。
- **激励与防滥用（面向多人社区时）**：中心按节点贡献的有效公开索引数与边缘响应次数统计配额/积分，并支持单个节点设置上行带宽限速、每日对外提取次数上限及“仅团队内可见”。

---

## 4. 核心数据模型（Day 1 预埋多租户/共享/向量合约字段）

> [!TIP]
> 在 Phase 1 单机 SQLite 阶段就把 `owner_id`、`space_id`、`visibility`、`license`、`embedding_model_id` 建进表结构（默认填本机值），后期接入 `atujii-registry` 多人中心网络时，**表结构与同步协议完全平滑兼容，无需重构**。

```sql
-- 1. 存储节点（本机 / 个人 NAS / 团队成员节点）
CREATE TABLE nodes (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local', -- 归属用户 ID（中心互联用）
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                     -- 'local' | 'nas' | 'edge_peer'
    base_url TEXT,                          -- LAN/Tailscale 直连地址（可选）
    root_paths_json TEXT NOT NULL,          -- 监听目录与每目录默认共享策略
    path_mappings_json TEXT,                -- 各客户端本地 SMB 挂载路径映射
    capabilities_json TEXT,                 -- 节点能力声明: {"ffmpeg":true,"f3d":true,"blender":false,"gpu":true}
    status TEXT DEFAULT 'online',
    last_seen_at INTEGER
);

-- 2. 协作空间 / 共享圈子（支持私域团队、好友互通、公开池）
CREATE TABLE spaces (
    id TEXT PRIMARY KEY,                    -- 'personal' | 'team_xxx' | 'public_pool'
    name TEXT NOT NULL,
    access_mode TEXT NOT NULL,              -- 'private' | 'invite_only' | 'public'
    created_at INTEGER
);

-- 3. 统一多模态资产主表（图片 / 视频 / 3D / 音频）
CREATE TABLE assets (
    id TEXT PRIMARY KEY,                    -- UUIDv7（全局唯一，跨人合库不冲突）
    owner_id TEXT NOT NULL DEFAULT 'local',
    node_id TEXT NOT NULL REFERENCES nodes(id),
    space_id TEXT NOT NULL DEFAULT 'personal',
    visibility TEXT NOT NULL DEFAULT 'private', -- 'private' | 'space' | 'public'
    license TEXT NOT NULL DEFAULT 'private',    -- 'private' | 'cc0' | 'cc_by' | 'commercial_ok'
    rel_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,             -- BLAKE3 哈希（跨人/跨设备去重与秒传校验）
    modality TEXT NOT NULL,                 -- 'image' | 'video' | 'model_3d' | 'audio'
    ext TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    aspect_ratio REAL,
    duration_ms INTEGER,
    fps REAL,
    dominant_colors_json TEXT,
    -- image: EXIF / ComfyUI workflow / SD prompt
    -- model_3d: { polycount, has_rig, animations[], textures[], bbox[] }
    extra_meta_json TEXT,
    ai_summary TEXT,
    tags_json TEXT,
    rating INTEGER DEFAULT 0,
    sync_rev INTEGER DEFAULT 0,             -- 增量同步版本号（上报中心用）
    created_at INTEGER,
    indexed_at INTEGER,
    UNIQUE(node_id, rel_path)
);

-- 4. 视频镜头分段表（让视频拆解到镜头与时间码）
CREATE TABLE video_shots (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    shot_index INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    keyframe_ms INTEGER NOT NULL,
    keyframe_proxy_path TEXT,
    caption TEXT,
    camera_motion TEXT,
    shot_type TEXT,
    transcript TEXT
);

-- 5. 3D 模型标准多视角代理表
CREATE TABLE model_views (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    view_angle TEXT NOT NULL,               -- 'front' | 'side' | 'back' | 'iso' | 'wireframe'
    proxy_path TEXT NOT NULL
);

-- 6. 向量元信息（强制绑定模型合约版本，确保多人跨节点向量可混搜）
-- 边缘端落 sqlite-vec，中心端落 Qdrant（通过统一 VectorStore Trait 屏蔽差异）
-- VectorPayload: { embedding_model_id: "siglip2-base-patch16-naflex-v1",
--                  entity_type, entity_id, asset_id, owner_id, space_id,
--                  visibility, license, node_id, timestamp_ms, view_angle }

-- 7. 生成资产血缘关系（AI 视频生成闭环溯源）
CREATE TABLE asset_lineage (
    id TEXT PRIMARY KEY,
    output_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    source_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    source_timestamp_ms INTEGER,
    role TEXT NOT NULL,                     -- 'first_frame' | 'end_frame' | 'style_ref' | 'motion_ref' | '3d_depth_ref'
    prompt TEXT,
    workflow_json TEXT,
    created_at INTEGER
);

-- 8. 持久化异步任务队列（抗中断、可观察进度）
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    asset_id TEXT REFERENCES assets(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL,                 -- 'ingest' | 'video_shots' | '3d_views' | 'embed_siglip' | 'vlm_caption' | 'asr' | 'sync_push'
    status TEXT DEFAULT 'pending',
    priority INTEGER DEFAULT 0,
    error_msg TEXT,
    updated_at INTEGER
);
```

*(全文检索层：边缘端使用 SQLite FTS5，中心端使用 PostgreSQL `pg_trgm` / Meilisearch / Qdrant 稀疏向量，同样通过 `SearchBackend` Trait 抽象。)*

---

## 5. Agent-First 黄金 MCP 协议（8 + 2 工具设计）

所有工具通过 `rmcp` 同时支持 **Streamable HTTP（供 NAS/局域网/远程 Agent）** 与 **stdio（供本机 CLI Agent）**，带 Bearer Token 鉴权与显式节点权限隔离：

| 分组 | 工具名 | 核心参数与返回值 |
| :--- | :--- | :--- |
| **多模态召回** | `search_assets` | 参数：`query`, `modalities[]`, `scope`（`my_nodes` \| `space:<id>` \| `public`）, `licenses[]`, `online_only`, `aspect_ratio`, `min_res`, `has_rig`, `duration_range`, `limit`。返回轻量 JSON 摘要（含 `owner`, `license`, `node_status`，不含大图，省 Token）。 |
| **以图搜万物** | `search_similar` | 参数：`image_path_or_url`, `modalities[]`, `scope`, `licenses[]`, `limit`。跨人跨模态以图搜图、搜相似视频帧、搜相似 3D 模型。 |
| **深度元信息** | `get_asset_detail` | 返回完整信息：视频的全部分镜列表与字幕、图片的 ComfyUI Prompt、3D 模型的骨骼/动画/材质/面数清单、授权协议与节点在线状态。 |
| **帧级精定位** | `inspect_video_frames` | 参数：`asset_id`, `start_ms`, `end_ms`, `grid="4x3"`。本机或远端边缘节点动态拼出带 `ms/帧号` 水印的 Contact Sheet 返回给 VLM 选帧。 |
| **3D 视觉审阅** | `inspect_3d_views` | 返回 3D 模型四视图拼图 + 结构报告，让 Agent 判断角度、风格与是否可动画化。 |
| **交付：原帧** | `extract_frame` | 参数：`asset_id`, `timestamp_ms`, `format="png"`。边缘无损抽取指定帧，本机/SMB 返回原生路径，跨人节点返回临时签名 URL。 |
| **交付：片段** | `extract_clip` | 参数：`asset_id`, `start_ms`, `end_ms`, `transcode?`。精确切出参考动作/B-Roll 片段（受节点限流/配额控制）。 |
| **交付：3D 控制图** | `render_3d_pass` | 参数：`asset_id`, `camera_angle`, `pass="rgb"\|"depth"\|"wireframe"\|"normal"`。由持有原模型的边缘节点用 `f3d`/Blender 输出指定机位的参考图或深度控制图给视频生成模型！ |
| **闭环（二期）** | `ingest_generated` | 把 Agent 生成的新图/视频入库并写入 `asset_lineage` 血缘表。 |
| **闭环（二期）** | `export_timeline` | 将 Agent 选定的一组 `video_shots` 直接导出为 **剪映草稿 / FCPXML / OTIO**。 |

---

## 6. 建议的新仓库 Monorepo 目录规划

保留原项目 [src/](file:///Users/jzj/codes/image-management/src) 作为 UI 组件资产库（后续按需移植精华组件），新架构采用清晰的 Rust + React Workspace，将**边缘节点**与**云端多人中心**拆成共用核心的独立二进制：

```text
atujii-v2/
├── Cargo.toml                  # Rust Workspace 根配置
├── crates/
│   ├── atujii-proto/           # 共享协议: 数据模型、MCP Schema、云边 RPC 隧道协议、向量合约版本
│   ├── atujii-core/            # 存储 Trait (SQLite+vec / Postgres+Qdrant)、混合检索、权限与血缘
│   ├── atujii-indexer/         # 文件监听、FFmpeg 镜头/拼图/抽帧、F3D/Blender 3D 管线
│   ├── atujii-ai/              # SigLIP 2 ONNX 推理 (ort) + 外部 VLM/ASR Provider 抽象
│   ├── atujii-mcp/             # rmcp 8+2 MCP 工具实现（同时驱动边缘节点与云端中心！）
│   ├── atujii-node/            # 边缘节点守护进程（个人 NAS Docker / 本机后台 / 反向隧道客户端）
│   └── atujii-registry/        # 云端中心聚合服务（多人索引汇聚、Space ACL、反向隧道调度网关）
├── apps/
│   └── desktop/                # Tauri v2 超薄跨平台客户端（直连本机/NAS 或 中心多人共享网络）
│       ├── src/                # React 18 + Tailwind + Vite
│       └── src-tauri/          # Tauri v2 壳（内嵌 atujii-node 或连接远程节点/中心 + 原生拖出）
├── workers/
│   ├── blender-worker/         # 可选：.blend 解析与 EEVEE/Cycles 深度/法线渲染脚本
│   └── comfyui-bridge/         # 复用原项目 comfyui_client，供 Agent 缺失素材时生成补拍
└── docker/
    ├── Dockerfile.node         # 边缘 NAS 多架构镜像 (amd64/arm64, 内置 ffmpeg + f3d osmesa + SigLIP2)
    ├── Dockerfile.registry     # 云端中心聚合服务镜像 (配合 Postgres + Qdrant + R2)
    └── docker-compose.yml      # 一键部署模板
```

---

## 7. 五阶段实施路线图（严格“先打穿单机痛点 → 个人 NAS → 薄 UI → 多人中心互联”）

### Phase 1（第 1–3 周）：Zero-UI Edge Node + MCP MVP（先验证核心痛点）
**目标**：一行 UI 不写，先把“Agent 找图 + 找视频精确帧 + 找 3D 模型与深度图”彻底跑通，同时在表结构和 Trait 层为后期多人互联留好标准接口。
- [ ] 搭建 Rust Workspace：`atujii-proto` + `atujii-core`（含 `VectorStore` Trait 与预埋 `owner_id/space_id/visibility/license`）+ `atujii-indexer` + `atujii-ai` + `atujii-mcp` + `atujii-node`。
- [ ] 实现 SQLite（WAL + FTS5 + `sqlite-vec`）与增量目录扫描（BLAKE3 去重）。
- [ ] 打通 3 条入库管线：图片（含 SD/ComfyUI Prompt）、视频（FFmpeg 场景切分 + 自适应关键帧）、3D（`f3d` 四视图 + 基础结构解析）。
- [ ] 接入 **SigLIP 2 ONNX**（锁定 `siglip2-base-patch16-naflex-v1` 合约），跑通中英跨模态检索 + 以图搜万物。
- [ ] 用 `rmcp` + `Axum` 上线前 8 个核心 MCP 工具。
- **阶段验收标准**：接入你日常使用的 AI Agent，用真实素材库实测 10 秒内精准找到目标视频帧并无损导出 PNG，且找到目标 3D 模型并输出正面图和 Depth 深度图。

### Phase 2（第 4–6 周）：个人 NAS Docker 化 + 深度视频理解 + 多设备互联
**目标**：让整套引擎常驻个人 NAS/主力机，解决个人多电脑统一管理与“真正读懂视频”。
- [ ] 构建 `Dockerfile.node`（`amd64/arm64`，含 `ffmpeg` + `f3d` OSMesa），在 NAS / 主力机一键部署。
- [ ] 接入可插拔异步 AI Worker：批量视频 Contact Sheet → VLM（Ollama / Gemini / Qwen-VL API）生成镜头级描述（运镜/景别/情绪）+ 可选 ASR 语音字幕对齐。
- [ ] 实现个人多设备 `Node` 互通：SMB 路径映射零拷贝 + HTTP `206 Range` 代理流 + `cloudflared`/Tailscale 跨网访问。
- [ ] 补齐可选 `blender-worker`（`.blend` 与骨骼/动画提取）。
- **阶段验收标准**：NAS 7×24 自动入库；笔记本/另一台电脑上的 Agent 零拷贝拿到 NAS 上的目标帧与 3D 控制图。

### Phase 3（第 7–9 周）：Tauri v2 超薄跨平台客户端（人类审核与控制面板）
**目标**：用极薄的 Tauri v2 壳把桌面体验做精致，超越 Serpent 的体量与体验，同时提供共享权限开关界面。
- [ ] 初始化 Tauri v2 (`apps/desktop`)，建立 `ApiClient + TauriBridge` 抽象层（单机内嵌 `atujii-node`，NAS/中心模式一键切换）。
- [ ] 选择性移植现有 [src/](file:///Users/jzj/codes/image-management/src) 精华 UI（虚拟瀑布流、标签/主色筛选、快捷键、多语言），废弃 Electron 与 PouchDB，提供旧库 `images.json` 一键迁移工具。
- [ ] 新增核心控制台视图：视频镜头时间轴与雪碧图 Hover 预览、3D 四视图预览、目录共享/版权策略设置面板、Agent 选材历史与原生拖出到剪映/PR/Blender（`tauri-plugin-drag`）。

### Phase 4（第 10–13 周）：多人中心化聚合网络 `atujii-registry`（生态壁垒跃迁）
**目标**：把许多人的电脑/NAS 连成一个中心化多模态素材查询网络，同时做到中心零原片存储成本。
- [ ] 实现 `atujii-core` 的云端存储后端适配器：**PostgreSQL + Qdrant + Cloudflare R2/S3**（边缘与云端复用同一套 `atujii-mcp` 代码！）。
- [ ] 实现 **`atujii-registry` 反向隧道网关（WS/QUIC）**：边缘 `atujii-node` 主动建连、维持心跳、按 `sync_rev` 增量推送标记为 `space/public` 的元数据 + SigLIP 2 向量 + 15KB 缩略图，支持一键撤回共享。
- [ ] 实现 **远程按需边缘执行协议**：Agent 调中心 `inspect_video_frames` / `extract_frame` / `render_3d_pass` → 中心路由到目标在线节点本地执行 → 直传临时签名 R2 URL 交付；大文件支持 P2P 打洞或限流配额。
- [ ] 上线多租户 **Space（私域团队/好友圈/公开合规池）**、用户鉴权、版权标签过滤（`CC0` / `商用授权`）与节点贡献度/限流机制。
- **阶段验收标准**：邀请 3–5 位视频自媒体朋友接入各自 NAS/电脑，各自只开放指定原创/空镜/3D 文件夹，任何人的 AI Agent 接入中心 MCP 即可跨全员素材库毫秒搜帧、按需抽图，且云端中心服务器几乎不占存储与带宽。

### Phase 5（第 14 周+）：视频生成闭环 & 全生态扩展
- [ ] `export_timeline`：一键导出 **剪映草稿 / FCPXML / OTIO**。
- [ ] **生成式补拍联动**：复用 [comfyui_client](file:///Users/jzj/codes/image-management/comfyui_client) 与视频生成 API，搜不到素材时 Agent 自动生成并回写入库 + 血缘追踪。
- [ ] **浏览器采集插件** + **Tauri v2 移动端（iOS/Android）** 随手拍传回 NAS 入库。

---

## 8. 已锁定的启动决策（Confirmed）

1. **首批宿主机与算力环境**：**Windows 算力主力机（带 GPU）**
   - 工程约束：路径存储统一规范化为 POSIX 相对路径（入库转 `/`、本机访问按 OS 还原）；外部工具（`ffmpeg.exe` / `ffprobe.exe` / `f3d.exe`）支持 PATH 自动发现与配置覆写；ONNX Runtime 优先启用 GPU 加速（CUDA / DirectML），无 GPU 时无缝降级 CPU；同时保持纯跨平台 Rust 代码，方便 Phase 2 无缝编出 Linux `amd64/arm64` NAS Docker。
2. **代码仓库组织方式**：**重新建立一个干净的独立新仓库**
   - 不直接耦合原 Electron/PouchDB 仓库，保持 Rust Workspace + Tauri v2 极致清爽；Phase 3 构建桌面薄壳时再按需从旧仓库挑选 React UI 组件。
3. **默认 AI 推理策略**：**本地纯免费优先 + Gemini API 按需兜底**
   - 默认层（0 费用）：本地 **SigLIP 2 ONNX** 统一视觉/文本向量检索（支持中英双语 + 原始纵横比）+ FFmpeg 场景切分/拼图/抽帧 + F3D 四视图与深度图渲染 + SQLite FTS5 全文检索；
   - 兜底增强层（可配置开关，默认关闭或仅针对低置信度/用户主动触发的深度视频理解）：接入 **Gemini API**（原生支持视频/拼图多模态理解，性价比极高）生成镜头级描述与复杂帧语义推理。
