# RMUC 2027 新版 LED 点阵视觉标靶检测与位姿追踪交接文档

> **项目背景**：高校机器人竞赛（RoboMaster University Championship 2027 制作规范）视觉感知与开源 3D 物理仿真验证项目。核心任务是对比赛机器人上的 **18×16 LED 矩阵视觉标靶面板**（外圈 60 颗定色灯珠构成 `106 × 91 mm` 标准几何矩形框，内部 `14×12` 点阵显示编号/图标）进行实时检测、亚像素 4 角点提取、6-DoF PnP 位姿求解与 EKF 状态估计。

---

## 1. 仓库状态与当前 Git 基线

本次交付已在两个仓库分别完成本地提交（均已通过编译与测试，未执行远程 push）：

| 仓库 | 本地路径 | 当前分支 | 最新 Commit | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 视觉感知与状态估计栈 | `/home/ljq/Desktop/ljq_zq/vision-d` | `rm2027-bevy` | `4ea032f` | 独立开发分支；`standard3` 与 `sentry` 分支保持原状未改动，**严禁跨分支随意合并** |
| Bevy 3D 物理仿真环境 | `/home/ljq/Desktop/ljq_zq/bevy_robomaster_simulator` | `master` | `3ee527d` | 仅提交 RMUC 2027 LED 面板建模、物理碰撞层修复与 Marker 位姿恢复 6 个文件 |
| 模型训练与数据集工程 | `/home/ljq/Desktop/ljq_zq/rm2027_yolo` | （非 git） | `v3` | 数据生成、YOLOv8n-pose 训练脚本与 `v1/v2/v3` 权重归档 |

---

## 2. 已完成架构与关键技术细节

### 2.1 Bevy 3D 仿真环境（`bevy_robomaster_simulator`）
- **18×16 LED 矩阵面板程序化建模**（`src/robomaster/armor/rm2027.rs`）：严格按 2027 赛规附录 3 建模 6 种合法图案（`1, 3, 4, 7, Base, Outpost`），外框灯环中心距 `106 × 91 mm`，支持自发光强度热更新与 `config.toml` 中 `style = "rm2027"` 切换。
- **物理碰撞隔离**：`RM2027_COLLIDER` 使用 `ColliderDensity(0.0)` 且仅开启交互检测层，避免高 `136 mm` 外壳与地面发生干涉卡住底盘移动。
- **通用 Marker 位姿恢复**（`src/robomaster/armor/construct.rs`）：`OUTPOST.glb` 中蓝方旋转标靶节点 `D/E/F_ARMOR_ROOT` 的旋转被烘焙进了网格顶点且 `F` 节点存在 `2.02 m` 根偏移；现已统一通过 `compute_rm2027_mount_transform` 从 `*_MARKER` 网格顶点中心与面法向恢复精确局部变换（`+Y` 内法向、`-Y` 发光面外法向、`+Z` 世界向上投影），并同步映射 `MarkerData` / `VertexData`。

### 2.2 视觉检测与亚像素角点精修管线（`vision-d`）
采用 **两级混合视觉架构**（`yolo_name: rm2027_pose`）：

1. **Stage 0 — 12 类 YOLOv8n-pose 粗定位（OpenVINO FP16）**
   - 代码：`tasks/auto_aim/yolos/rm2027_pose.hpp/.cpp`
   - 类别顺序（严格对应 `rm2027_pose.yaml`）：
     - `0..5`：`blue_{1, 3, 4, 7, base, outpost}`
     - `6..11`：`red_{1, 3, 4, 7, base, outpost}`
   - 模型权重（均源自 `v3` 同一份 PyTorch 权重导出）：
     - `assets/rm2027_yolov8n_pose.xml/.bin`（`416×416`，输出 `[1, 24, 3549]`，CPU ~4.8 ms）
     - `assets/rm2027_yolov8n_pose_640.xml/.bin`（`640×640`，输出 `[1, 24, 8400]`，CPU ~9.5 ms，当前仿真配置默认启用）

2. **Stage 1 / 2 — OpenCV 4 边外环亚像素精修与分级容错（`rm2027_edge_fitter.hpp/.cpp`）**
   - **信号预处理**：团队色差 + 过曝白芯平滑补全 + 红方 `5×5` 真红邻域门控（`R-G > 55 && R-B > 45`，彻底抑制标靶上方黄色状态灯条干扰）。
   - **亚像素脊线扫描**：切向 1 个 LED 周期 5-tap 加权平滑 + FW65M 连续插值跨点 + Huber/L2 二次内点直边拟合 + 上下横边外溢保护（防止大斜视凹槽自遮挡时竖边误锁内部数字笔画）。
   - **两阶段融合逻辑**（`rm2027_pose.cpp`）：
     - **Stage 1（无先验自由精提取）**：无遮挡标靶直接锁至 `0.08~0.19 px`（`Tier 1`）；通过中心对齐 + 宽高比一致性（`ar_consist >= 0.84`）+ 单边对称内缩校验防止单侧不透明遮挡误缩；对暗背景中先验偏大但物理完整的标靶，调用 `classify_rm2027_pattern`（官方 18×16 点阵 NCC >= 0.72）做 ~0.04 ms 物理兜底校验。
     - **Stage 2（YOLO-pose 先验引导融合）**：局部遮挡或大斜视单边不可见时进入 `Tier 2`，保留可见边亚像素直边 + 遮挡边使用 Pose 先验，求交得到完整 4 角点。
     - **误检门控**：当自由与先验两阶段均跌入 `Tier 3` 且置信度 `< 0.85` 时，若有效外环边数为 `0` 或仅 `1` 条且长宽比 `< 0.45`（典型特征为场地立柱竖直装饰灯带），直接过滤。
     - **远距小标靶全分辨率类别纠偏**：对 `Tier 1` 且 `conf < 0.78 && span < 55 px` 的小目标，在原图全分辨率 ROI 上执行 18×16 官方模板 NCC，满足 `score >= 0.62` 且领先次佳 `>= 0.12` 时纠正类别。

3. **PnP 几何与状态估计适配**
   - `tasks/auto_aim/solver.hpp/.cpp`：支持通过 YAML 配置 `pnp_small_armor_width: 0.106`、`pnp_big_armor_width: 0.106`、`pnp_lightbar_length: 0.091`。
   - `tasks/auto_aim/tracker.cpp`：针对旋转标靶（`outpost`，三块面板存在 `±0.102~0.204 m` 阶梯高度差），在 `id = 1/2` 高度状态方差尚未收敛前，按 `hypot(base_gate_px, 3 * sigma_z * fy / dist)` 动态放宽图像角点 RMS 关联门限，收敛后自动收回至原门限 `50 px`。
   - `src/sentry_sim_auto_aim.cpp`：预览态（闭环开关未开启）下持续复位 `tx_yaw`，防止指令积分漂移。

---

## 3. 当前量化基线指标

### 3.1 全量 729 张验证集（788 块标靶）C++ OpenVINO + 精修端到端精度
由 `./build/rm2027_pose_e2e_test configs/sim_daedalus_rm2027_pose.yaml <out.png> --val-bench` 实测：

| 验证分桶 | 检出率 | Mean 误差 | P50 | P95 | Max | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `real_2m`（实拍 2 m） | 124/126 (98.4%) | **0.40 px** | 0.36 px | 0.75 px | **1.52 px** | 零大误差离群点 |
| `real_5m`（实拍 5 m） | 198/201 (98.5%) | **0.99 px** | 0.67 px | 2.66 px | **3.58 px** | 状态灯条零干扰 |
| `bezel`（大斜视凹槽自遮挡） | 152/155 (98.1%) | **1.14 px** | 0.89 px | 2.86 px | **3.74 px** | 不内缩到内部数字 |
| `occ`（外部局部遮挡） | 52/53 (98.1%) | **1.48 px** | 1.15 px | 3.23 px | **4.26 px** | 无单侧内缩崩坏 |
| `synth`（12 类合成全图案） | 258/261 (98.9%) | **0.55 px** | 0.50 px | 1.21 px | **2.75 px** | 含 16×16 远距标靶 |

### 3.2 `416×416` vs `640×640` 在 `1440×1080` 远距（5.4 m）场景实测对比
- `416×416`（3.46× 下采样）：~150 FPS，但在 5.4 m 处标靶缩成 ~`5×7 px`，旋转标靶 5 帧抓拍 0/5 正确分类且出现装饰灯带误检；
- `640×640`（2.25× 下采样）：~95 FPS，5.4 m 处 5/5 稳定 `Tier 1 (g=1111)` 正确分类，零装饰灯带误检。

---

## 4. 下一阶段迭代路线（Phase 1 + Phase 2）

### Phase 1：两级动态 ROI 裁剪管线（全图搜寻 + 追踪态 1:1 局部裁剪）

**目标**：在不牺牲全视野搜索能力的前提下，在追踪态直接从 `1440×1080` 原图裁剪局部窗口（零下采样或低倍下采样）送入 `416×416` 网络，同时获得 **~150 FPS 高帧率** 与 **5~8 m 远距 1:1 高清检测精度**。

**具体实施方案**：
1. **扩展动态 ROI 接口**（`tasks/auto_aim/yolo.hpp`、`tasks/auto_aim/yolos/rm2027_pose.hpp/.cpp`）：
   - 在 `YOLOBase` 或 `RM2027PoseDetector` 中新增可选的逐帧 ROI 方法，例如：
     `detect_with_roi(const cv::Mat & raw_img, const cv::Rect & dynamic_roi, int frame_count)`（或 `set_dynamic_roi(std::optional<cv::Rect>)`）。
   - 复用 `rm2027_pose.cpp` 已有的偏移还原逻辑：
     - 将 `dynamic_roi` 裁剪到 `[0, raw_img.cols) × [0, raw_img.rows)` 内；
     - 仅对该局部子图做缩放/贴图（当 `dynamic_roi` 尺寸 `<= 416×416` 时可保持 `scale = 1.0` 直接 1:1 贴图，零双线性模糊损失）；
     - 解析输出后，对每个检测框和 4 个关键点加上 `(roi.x, roi.y)` 变换回原图坐标系，再在原图上执行 Stage 1/2 亚像素 4 边精修（确保精修不受 ROI 裁切边界影响）。
2. **闭环调用策略**（`src/sentry_sim_auto_aim.cpp` 与实车检测入口）：
   - **`lost` 状态**：关闭动态 ROI，使用全图（`640×640` 或 `416×416`）全视野搜索；
   - **`detecting / tracking / temp_lost` 状态**：
     - 将上一帧 Tracker 预测的标靶中心通过 `solver.world2pixel(...)` 投影到图像坐标 `(u_pred, v_pred)`；
     - 根据标靶估计距离 `d` 自适应决定裁剪边长 `S`：
       - `d >= 3.0 m`：`S = 416`（1:1 原图像素直输，远距清晰度比全图 `640` 高 **2.25×**）；
       - `1.5 m <= d < 3.0 m`：`S = 544` 或 `640`（留足整个机器人旋转包络，避免两块相邻标靶出框）；
       - `d < 1.5 m`：直接回退全图（标靶本身已很大，不需要裁剪）。
     - 裁剪窗口中心放在 `(u_pred, v_pred)`，边界夹紧到图像范围内（同时保持窗口大小不缩小，仅平移窗口框）。
   - **快速失锁回退（防跟丢）**：
     - 维护 `roi_miss_count`；若动态 ROI 模式下连续 `>= 2` 帧未检出目标，下一帧自动切回全图推理重捕；
     - 可选：每 `N` 帧（如每 15 帧）穿插 1 帧全图，或保持双推理引擎/同模型切换，以兼顾多目标切换发现。
3. **验证标准**：
   - 在 Bevy 仿真 `5.4 m` 旋转标靶与 `2~6 m` 移动旋转机器人场景下：
     - 帧率回到 **>= 135 FPS**（416 局部 1:1 输入）；
     - `5.4 m` 检出率 **>= 98%**，类别稳定 `outpost`，`tracking` 连续无周期性掉锁；
     - 急转云台或快速切换目标时，回退全图重捕延迟 `<= 2` 帧。

---

### Phase 2：`v4` 模型数据增强与增量微调

**目标**：从模型权重根源消除背景灯带误检，补齐远距/局部裁剪尺度分布，并在获得完整实拍素材后补齐 `outpost / base` 真实域分布。

**现有训练环境与脚本**：
- Python / CUDA 环境：`/home/ljq/yolo-env/bin/python`（PyTorch 2.14.1+cu130, RTX 4060, Ultralytics 8.4.231）
- 数据集与脚本目录：`/home/ljq/Desktop/ljq_zq/rm2027_yolo/`
  - 数据构建脚本：`build_dataset.py`
  - 训练脚本：`train_rm2027_pose.py`
  - 数据配置：`rm2027_pose.yaml`（5,014 train / 729 val）
  - 当前最佳起点权重：`runs/rm2027_yolov8n_pose_v3/weights/best.pt`

**3 类高优先级增量数据**：
1. **困难负样本（Hard Negatives，空标签 `.txt`，300~500 张）**：
   - 从 Bevy 仿真（各视角场地立柱蓝/红灯带、能量机关灯条、补给区灯带、反光地面）和实车场地录屏中采集**不含任何标靶面板**的背景帧，对应生成空 `.txt` 标签文件加入训练集（比例控制在总训练集的 8%~12%）。
   - 效果：从特征层面教会 YOLO 区分“单条装饰灯带”与“闭合 LED 矩阵标靶”，不再仅依赖后处理门控。
2. **动态 ROI 裁剪尺度样本（Crop-Scale Augmentation，~600 张）**：
   - 对现有高质量实拍/合成标注图，以标靶为中心按 `416×416` / `512×512` 随机抖动裁剪（同步平移并归一化 bbox 与 4 个关键点坐标），模拟 Phase 1 跟踪态 1:1 局部输入的视场占比与边界截断情况。
3. **补齐缺失实拍类别（取决于新素材到位情况）**：
   - 说明：此前 `/media/ljq/USB/新装甲板视频素材-无声音.zip` 在 `4.29 GB` 处因拷贝中断全部填充为 `0x00`，因此仅提取出 13 段有效视频（涵盖 `1/3/4/7`）；当前 **`outpost` 与 `base` 均为 100% 合成数据**。
   - 待拿到完整无损压缩包或实车工业相机录制的 `3~7 m` 真实旋转标靶/基地视频后，沿用 `build_dataset.py` 中的 `5×5` 真红门控自动标注管线（确保状态灯条零污染）并入 `v4` 微调。

**`v4` 训练与导出建议**：
- 基于 `runs/rm2027_yolov8n_pose_v3/weights/best.pt` 微调 `25~35 epochs`，较小学习率（如 `lr0=0.002`, `cos_lr=True`, `close_mosaic=10`），严控 `hsv_h <= 0.015` 防止红蓝颜色混淆；
- 训练完成后分别导出 `416×416`（供 Phase 1 动态 1:1 ROI 使用）和 `640×640`（供全图搜寻备用）的 OpenVINO FP16 IR 到 `vision-d/assets/`；
- 必须通过 `rm2027_pose_e2e_test --val-bench`（全部 729 张验证集 + 9 框放大图目视核验 + Bevy 场地灯带负样本 0 误检核验）后方可替换部署权重。

---

## 5. 常用构建与验证命令速查

```bash
# 1. 编译视觉栈与测试程序
cd /home/ljq/Desktop/ljq_zq/vision-d
cmake --build build --target sentry_sim_auto_aim rm2027_edge_fitter_test rm2027_pose_e2e_test auto_aim_model_test -j$(nproc)

# 2. 运行单元测试与全量 729 张验证集基准
./build/rm2027_edge_fitter_test
./build/auto_aim_model_test
./build/rm2027_pose_e2e_test configs/sim_daedalus_rm2027_pose.yaml /tmp/e2e_verify.png --val-bench

# 3. 编译并运行 Bevy 仿真环境测试
cd /home/ljq/Desktop/ljq_zq/bevy_robomaster_simulator
cargo build --bin daedalus && cargo test rm2027

# 4. 启动本地仿真 + 视觉闭环验证（分别在两个终端运行）
cd /home/ljq/Desktop/ljq_zq/bevy_robomaster_simulator && cargo run --bin daedalus
cd /home/ljq/Desktop/ljq_zq/vision-d && ./build/sentry_sim_auto_aim configs/sim_daedalus_rm2027_pose.yaml

# 5. 导出任意输入尺寸的 OpenVINO FP16 模型（416 或 640）
/home/ljq/yolo-env/bin/python -c "from ultralytics import YOLO; YOLO('/home/ljq/Desktop/ljq_zq/rm2027_yolo/runs/rm2027_yolov8n_pose_v3/weights/best.pt').export(format='onnx', imgsz=416, opset=12)"
python3 -c "import openvino as ov; c=ov.Core(); ov.save_model(c.read_model('best.onnx'), 'rm2027_yolov8n_pose.xml', compress_to_fp16=True)"
```
