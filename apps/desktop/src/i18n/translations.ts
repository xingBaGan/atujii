export type Locale = 'zh' | 'en';

export const TRANSLATIONS = {
  zh: {
    appTitle: 'Atujii Studio',
    subtitle: 'Agent-First 多模态素材控制台',
    modeEmbedded: '本机内嵌',
    modeNas: '个人 NAS',
    modeRegistry: '中心共享池',
    connect: '连接',
    connected: '已连接',
    disconnected: '未连接',
    scanNow: '增量扫盘',
    scanning: '扫盘中...',
    searchPlaceholder: '搜索图片、视频镜头、字幕、3D 模型或 ComfyUI 提示词…（按 / 聚焦）',
    navGallery: '素材库',
    navPolicy: '共享与目录策略',
    navLineage: 'Agent 选材血缘',
    navJobs: '队列 & 旧库迁移',
    allModalities: '全部',
    image: '图片',
    video: '视频',
    model3d: '3D 模型',
    audio: '音频',
    foldersTitle: '素材目录',
    allFolders: '全部目录',
    noFoldersHint: '可直接拖入文件夹至此窗口',
    rescanFolder: '重扫该目录',
    removeFolder: '移除目录及索引',
    colorFilter: '主色筛选',
    clearFilters: '清除筛选',
    tagsFilter: '热门标签',
    visibilityFilter: '共享范围',
    licenseFilter: '版权协议',
    ratingFilter: '最低评分',
    emptyGallery: '当前筛选条件下暂无素材。请先在「共享与目录策略」添加素材目录并点击「增量扫盘」，或使用「旧库迁移」导入 images.json。',
    inspectorEmpty: '选择任意素材查看镜头时间轴、3D 四视图、隐私权限与原生拖出。',
    videoTimeline: '视频镜头时间轴',
    generateContactSheet: '生成 4×3 拼图',
    extractFrame: '无损抽当前帧 PNG',
    dragToNle: '拖出到剪映 / PR / Blender',
    views3d: '3D 四视图与控制图渲染',
    renderPass: '渲染控制通道',
    curationPrivacy: '审核与共享权限',
    smbZeroCopy: '零拷贝 SMB 路径',
    copyPath: '复制路径',
    comfyPrompt: 'ComfyUI / SD 提示词',
    watchRoots: '监听目录与默认共享策略',
    addRoot: '添加目录',
    spacesTitle: '协作空间（Spaces）',
    createSpace: '新建空间',
    smbMappingsTitle: '多设备 SMB 挂载映射',
    savePolicy: '保存节点策略',
    lineageTitle: 'AI Agent 选材与生成血缘历史',
    lineageEmpty: '暂无生成血缘记录。当 AI Agent 通过 MCP `ingest_generated` 回写生成素材时会自动记录溯源链。',
    jobsTitle: '持久化异步任务队列',
    legacyMigrateTitle: '旧版 Electron / PouchDB `images.json` 一键迁移',
    legacyMigrateDesc: '无缝导入旧版标签（含中文翻译）、分类、主色、评分与收藏状态到 SQLite WAL + FTS5，彻底告别 Electron 与 PouchDB。',
    pickJson: '选择 images.json',
    runMigration: '开始迁移',
    shortcutsHint: '快捷键：/ 搜索 · ←/→ 切换 · 1-5 评分 · E 抽帧 · Esc 关闭',
  },
  en: {
    appTitle: 'Atujii Studio',
    subtitle: 'Agent-First Multimodal Asset Console',
    modeEmbedded: 'Embedded Local',
    modeNas: 'Personal NAS',
    modeRegistry: 'Central Registry',
    connect: 'Connect',
    connected: 'Online',
    disconnected: 'Offline',
    scanNow: 'Scan Roots',
    scanning: 'Scanning...',
    searchPlaceholder: 'Search images, video shots, transcripts, 3D models, or ComfyUI prompts… (press /)',
    navGallery: 'Asset Library',
    navPolicy: 'Sharing & Roots',
    navLineage: 'Agent Lineage',
    navJobs: 'Jobs & Migrate',
    allModalities: 'All',
    image: 'Image',
    video: 'Video',
    model3d: '3D Model',
    audio: 'Audio',
    foldersTitle: 'Folders',
    allFolders: 'All Folders',
    noFoldersHint: 'Drag & drop folders onto window',
    rescanFolder: 'Rescan folder',
    removeFolder: 'Remove folder & index',
    colorFilter: 'Dominant Color',
    clearFilters: 'Reset',
    tagsFilter: 'Top Tags',
    visibilityFilter: 'Visibility',
    licenseFilter: 'License',
    ratingFilter: 'Min Rating',
    emptyGallery: 'No assets match the current filter. Add a watch root in "Sharing & Roots" and click "Scan Roots", or import a legacy images.json.',
    inspectorEmpty: 'Select any asset to inspect its video shot timeline, 3D multi-views, sharing policy, or drag it out natively.',
    videoTimeline: 'Video Shot Timeline',
    generateContactSheet: 'Render 4×3 Contact Sheet',
    extractFrame: 'Extract Lossless PNG',
    dragToNle: 'Drag to CapCut / PR / Blender',
    views3d: '3D 4-View & Control Passes',
    renderPass: 'Render Control Pass',
    curationPrivacy: 'Curation & Sharing Policy',
    smbZeroCopy: 'Zero-Copy SMB Path',
    copyPath: 'Copy Path',
    comfyPrompt: 'ComfyUI / SD Prompt',
    watchRoots: 'Watch Roots & Default Sharing Policy',
    addRoot: 'Add Folder',
    spacesTitle: 'Collaboration Spaces',
    createSpace: 'Create Space',
    smbMappingsTitle: 'Multi-Device SMB Mount Mappings',
    savePolicy: 'Save Node Policy',
    lineageTitle: 'AI Agent Selection & Generative Provenance',
    lineageEmpty: 'No lineage records yet. When an AI Agent calls MCP `ingest_generated`, full source-to-output provenance appears here.',
    jobsTitle: 'Persistent Background Job Queue',
    legacyMigrateTitle: 'Legacy Electron / PouchDB `images.json` Migrator',
    legacyMigrateDesc: 'Migrate legacy tags (including Chinese translations), categories, dominant colors, ratings, and favorites into SQLite WAL + FTS5.',
    pickJson: 'Pick images.json',
    runMigration: 'Run Migration',
    shortcutsHint: 'Hotkeys: / Search · ←/→ Navigate · 1-5 Rate · E Extract Frame · Esc Close',
  },
} as const;

export type TranslationDict = (typeof TRANSLATIONS)['zh'] | (typeof TRANSLATIONS)['en'];

export function formatTimecode(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return '00:00.000';
  const clamped = Math.max(0, Math.round(ms));
  const hrs = Math.floor(clamped / 3_600_000);
  const mins = Math.floor((clamped % 3_600_000) / 60_000);
  const secs = Math.floor((clamped % 60_000) / 1_000);
  const rem = clamped % 1_000;
  const pad2 = (n: number) => String(n).padStart(2, '0');
  const pad3 = (n: number) => String(n).padStart(3, '0');
  return hrs > 0
    ? `${pad2(hrs)}:${pad2(mins)}:${pad2(secs)}.${pad3(rem)}`
    : `${pad2(mins)}:${pad2(secs)}.${pad3(rem)}`;
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
