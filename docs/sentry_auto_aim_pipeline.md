# 哨兵自瞄建模与控制链路

两个哨兵入口按 `SDK 返回时刻 - exposure_ms/2 + serial_send_to_image_microseconds` 计算云台姿态查询时刻：SDK 返回时刻近似曝光结束，曝光时长取 front 相机配置；串口偏移用于修正原始反馈姿态查询时刻，负值使查询时刻提前。回放 JSONL 的 `capture_steady_ns` 保留 SDK 返回时刻，`gimbal_pose_query_steady_ns` 记录实际查询时刻。这是软件时间对齐，不代表硬件曝光或下位机采样时间戳。

启用 debug-jsonl 后，新增的 latency_*_ms 字段记录主机侧各阶段耗时，包括反馈等待、装甲检测、灯条检测、Tracker、Aimer、Planner、Shooter，以及命令生成和 TX 调用。latency_capture_to_process_start_ms 现在包含检测和有界队列等待；latency_capture_to_command_ready_ms 从相机适配器提供的帧时间戳计到命令决策完成；latency_capture_to_tx_return_ms 计到 gimbal.send() 返回，关闭 TX 时为 null。NUC 的海康时间戳在 SDK 返回图像后、主机开始颜色转换前生成，因此这些计时不包含传感器曝光和该时间戳之前的相机或驱动延迟；TX 调用返回也不表示下位机已执行指令。latency_loop_start_interval_ms 是相邻处理帧的主循环启动间隔，包含上一轮剩余工作与取下一帧的等待，首帧为 null。

`sentry_auto_aim_test` 的相机线程只采集图像并写入容量为 1 的最新帧队列，不等待推理；队列满时覆盖尚未开始推理的旧帧。1～3 个推理通道各自持有 YOLO 后处理、分类器和 OpenVINO `InferRequest`，可共享已编译模型。完成结果队列最多保留 3 帧。重排器同时记录已采集序号、待推理帧和正在推理的序号：缺失帧已被队列淘汰时立即跳过；仍在推理的缺口最多等待一帧名义间隔（1～25 ms），没有后续完成结果时以 200 ms 图像年龄为终点。迟到结果和图像时间不单调的结果不会进入 Tracker。Tracker/Aimer/Planner 仍在主线程串行运行，Tracker 在下一有效图像使用真实时间戳推进；过载跳帧不会被当成一次空检测。

JSONL 的 `pipeline_frame_status` 区分已完成推理的 `detected` 与 `no_detection`。`pipeline_capture_queue_drops` 和 `pipeline_result_queue_drops` 记录队列淘汰；`pipeline_known_drop_skips` 记录重排器立即跨过的已淘汰序号；`pipeline_reorder_skips` 记录有界等待后跳过的仍在排队或推理中的序号。`pipeline_late_result_drops` 和 `pipeline_timestamp_order_drops` 继续记录迟到与时间戳倒序。队列淘汰数与已知跳号数是同一批帧在不同阶段的计数，不应相加。`latency_inference_queue_wait_ms` 与 `latency_inference_result_wait_ms` 分开记录推理前排队和完成后等待。`latency_pipeline_backpressure_ms` 与 `pipeline_backpressure_events` 保留为兼容字段，当前始终为 0。

`debug-jsonl` 使用容量 32 的后台写入队列；主处理线程移动样本入队，队列满时丢弃新日志行并累计 `jsonl_dropped_samples_before_summary`，不等待磁盘。写线程最多积累 32 行或等待 100 ms 后批量序列化、写入和刷新；退出阶段先排空队列再写汇总与 shutdown。`run_summary` 记录 JSON 构造、Plotter 调用、JSONL 入队、序列化、流写入和刷新耗时 P50/P95。

`sentry.yaml` 与 `sentry_srm.yaml` 默认使用 `infer_workers: 2`、`infer_mode: throughput`；`sentry_auto_aim_test` 未指定命令行覆盖时读取 YAML。其他旧配置缺少这两个键时仍回退到 1/latency。多通道和 throughput 模式当前只支持 `yolo_name: yolov8`。显式性能对照仍使用 `--infer-workers` 和 `--infer-mode`：A 为 1/latency，B 为 2/latency，C 为 2/throughput，D 为 3/throughput。该入口从实时相机采图，A-D 需要重复相同目标动作、相机设置和日志条件，不能把同一 AVI 直接输入此程序作离线对照；先关注 `run_summary` 的 `capture_to_command_ready_p50_ms` / `p95_ms`、`effective_tracker_update_fps` 和队列丢帧数。启用 TX 时再看 `capture_to_tx_return_p50_ms` / `p95_ms`。图像时间戳是相机采集适配器写入的主机 `steady_clock` 时刻；HikRobot 路径在 SDK 返回图像缓冲后记录，当前没有硬件曝光时间戳，所以 `image_timestamp_accuracy_status` 会明确写为绝对准确度不可用。`feedback_bracket_p50_ms` / `p95_ms` 反映反馈插值样本间隔，不等于图像时间戳误差。

云台协议只有角度、模式、颜色和弹速，没有下位机采样时间戳。串口接收按字节流组包；一次读取若解析出多帧，JSONL 的 `wire_trace_events` 保留所有有效帧及 `batch_index`、`batch_frames`，姿态缓存只取最后一帧，并以本次读取完成的主机 `steady_clock` 时间标记。`read_started_steady_ns` 和 `read_completed_steady_ns` 是主机读操作边界，不代表下位机采样时间。图像时间最多等待 30 ms 的后侧反馈；两侧反馈间隔不超过 100 ms 才做四元数插值。`feedback_bracket_ms`、`latency_feedback_wait_ms` 记录配对情况；无有效配对写 `skip_reason: no_fresh_feedback_bracket`。这里的图像时间是主机收到 SDK 图像缓冲后的时间，不代表曝光时刻。

生产入口 `src/sentry_multithread.cpp` 与主相机回放入口 `src/sentry_auto_aim_test.cpp` 共用 Tracker、Aimer 和 Planner。每帧执行：

1. 获取主相机图像并检测装甲板、独立灯条；测试入口由独立推理通道检测，按帧序号经过有界重排后再交给 Tracker。随后按曝光中点估计和配置偏移计算的查询时刻插值云台姿态，供 Solver 建立世界坐标变换。
   `sentry_srm.yaml` 启用 IPPE 分层选择：相机前向几何、四角平均重投影误差不超过 1 px、扣除板相对车体 15°安装角后的车体倾斜不超过 15°依次作为硬门；可行候选再按预测完整 SO(3) 测地距离排序。若预测距离相差不超过 3°，按 model_id 使用上次被 Tracker 接受的原始姿态迟滞，完全不以 `branch_index` 维持身份。初始化无预测/历史时才以重投影误差选择。无候选过门时拒绝该帧观测并保留预测，不回退旧 PnP 路径；其他 YAML 默认保持旧行为。JSONL 同时记录各候选重投影门、重力门和车体倾斜。
2. 默认 `tracker_observation_model: uvl` 使用已关联装甲板的两根灯条，并把额外灯条按预测板的投影端点、长度和角度做一对一匹配；已由整板观测覆盖的模型板不再重复添加灯条因子。每条匹配灯条提供 `[角度,中心u,中心v,长度]`，同帧因子经 5 次 ESEKF 误差状态迭代统一更新。只有灯条时可延续已初始化目标，不能从单灯条初始化 LOST 目标。UVL 关联与更新共用 13 维状态生成的完整装甲板位姿，并按检测器的固定角点顺序计算关联代价。`sentry_srm.yaml` 启用 50 px 的四角 RMS 关联硬门限，其他配置默认关闭。状态顺序保持 `[cx,vcx,cy,vcy,cz,vcz,rot_z,wz,r,l,h,rot_y,rot_x]`，其中姿态增量通过 SO(3) 右乘注入；普通装甲板安装俯仰为 +15°，前哨站为 -15°。设为 `pnp_ypd` 可在离线回放中对比旧 PnP 更新路径。
   `sentry_srm.yaml` 的标准四板目标在同帧检测到两块板时，枚举首板 IPPE 分支和相邻板号，用两板像素 ESEKF 拟合后的有序四角 RMS 选择整车初值；最大单板 RMS 超过 50 px 的组合不采用。首次只有一块板仍按旧路径建轨；之后出现第二块同类板时最多重试四次双板建轨，失败则保留单板跟踪并记录警告。该配置还沿用同车 SRM 的 0.22 m 半径软先验和零半径差约束。联合 UVL 更新若令半径越过 0.05～0.5 m，会连同协方差一起回滚。
3. Tracker 同时维护一个与主目标几何分离的候选整车。候选要求连续通过关联更新达到 `min_detect_count`；主目标进入 `temp_lost` 时，候选合格则接管。两车分离门限由 `candidate_target_separation_m` 配置。
4. Aimer 根据 RX 实测弹速和二次阻力弹道选择物理装甲板并计算飞行时间。水平速度满足 `dv/dt=-k·v²`，竖直方向仍按重力自由落体；`ballistic_resistance` 的单位为 1/m，设为 0 时使用真空模型。
5. 两个哨兵入口给 Aimer 和 Planner 同一份横向速度滤波后的目标，以及 Aimer 当前选中的物理板号。Planner 的 yaw MPC 从最新云台反馈角和差分低通估计的角速度建立初态，pitch MPC 从目标预测轨迹建立初态；两轴按目标预测生成参考；每列的角速度只用同一块板前后各 10 ms 的目标角中心差分。主 MPC 在规划后 20 ms 的输出保留为诊断，最终 yaw 由按真实帧间隔推进的 TX 轨迹产生。换板前根据 Planner 未来选板预览进入 TX MPC，换板时不把新板角度阶跃直接下发；Tracker 目标代次变化且帧间连续时沿用上一条发送角与速度。
6. TX 预览窗口由 `planner_switch_preview_window_steps` 设置，单位为 10 ms/步，缺省 10 步；`sentry_srm.yaml` 使用 8 步。窗口内经连续两帧确认后开始预览；角加速度上限由 `planner_tx_max_yaw_acc_rad_s2` 独立控制，缺键默认 50 rad/s²，不受主 Planner 的 `max_yaw_acc` 放宽影响。有限但未收敛的候选仍可控制云台；开火还要求主求解收敛、当前板号一致、TX 已结束过渡、最终发送角与目标参考及最新反馈均对准，并通过 Shooter 与距离门限。新协议帧包含实际 TX yaw 的速度和加速度；协议编码器负责单位及 pitch 符号转换。

JSONL 记录 `planner_tx_prepare_steady_ns` 作为 TX 准备时刻；旧日志缺此字段时，回放用 `planner_start_steady_ns + latency_planner_ms` 近似。A/B/C/D 离线对照前先核对原策略回放与日志的 TX 角、阶段和开火门。

切板 TX 的 A/B/C/D 只由 `planner_tx_jsonl_replay INPUT.jsonl OUTPUT.jsonl CONFIG.yaml VARIANT [PREVIEW_WINDOW_STEPS]` 选择，不改变实机配置。A 组指定步数可单独扫描预览窗口，速度权重沿用 YAML 且不启用过渡：A 沿用 100 ms 预览和 YAML 速度权重；B 使用 140 ms 预览、速度权重 0；C 在 B 上加入以确认时刻已发送角和速度为锚点的最长 120 ms 五次 Hermite 过渡；D 在 C 上将 TX MPC 速度权重设为 5000。若确认时剩余时间短于 120 ms，C/D 自动缩短实际过渡时长。过渡两端匹配角度、角速度和零角加速度，区间外按端点速度线性外推；确认后冻结端点，防止后续预览更新重启过渡。回放 JSONL 输出 `tx_reference_yaw_deg`、`tx_reference_velocity_deg_s`、`tx_reference_replan_error_deg`、`phase01_reference_entry_error_deg` 与实际 `tx_blend_duration_ms`；汇总另列旧板偏差、换板时新板偏差及历史反馈条件下的开火资格变化。离线开火资格使用旧日志反馈，实机闭环效果需禁火验证。

JSONL 的 `planner_yaw_deg`、`planner_yaw_vel_rad_s`、`planner_yaw_acc_rad_s2` 是主 MPC 诊断；`planner_tx_raw_yaw_deg` 是当前板目标角，`planner_tx_yaw_deg` 是连续 TX 规划角，`cmd_yaw_deg` 及其 V/A 是实际交给协议编码器的命令。`planner_tx_phase` 为 0 跟板、1 预览换板、2 换板后追赶；`planner_tx_step_yaw_deg`、`planner_tx_to_raw_error_deg`、`planner_tx_mpc_*` 用于判定剩余尖刺来自预测、求解还是交接。`rx_feedback_*_vel_deg_s` 是主机接收时间差分并低通后的估计，不是下位机角速度测量。

Planner 的开火参考误差按最终 TX yaw 与当前板目标角计算，门限是 `fire_thresh`；反馈对准误差由目标弹道角和最新 RX 角计算，门限是 `planner_fire_alignment_thresh_rad`。换板预览及追赶阶段禁火。实车需要先禁火比较 `planner_target_yaw_deg`、`planner_tx_yaw_deg`、`cmd_yaw_deg` 与 RX，并检查 TX 阶段和求解残差；离线回放仅能检验历史输入下的反事实输出，不能替代新控制器闭环验证。

两个哨兵入口默认不发送指令。`--enable-tx=1` 开启云台指令发送；`--enable-fire=1` 开启火控请求，且必须同时启用 TX。串口仍打开以接收反馈。这两个入口由命令行控制火控，其他旧入口仍使用 YAML 的 `auto_fire`。`sentry.yaml` 保留原机器人标定；`sentry_srm.yaml` 使用本次提供的 1440×1080 内参与手眼标定，以及 17 ms 云台响应延迟估计。实际入口使用 yaw 反馈初态、pitch 目标初态、Aimer 板号和未来预览的 Planner 重载；反馈 pitch 仍用于开火对准；`Planner::plan(Target, bullet_speed)` 仍保留供原版路径对比。当前 V/A 协议发送 38 字节小端帧，包含绝对 yaw/pitch、目标角速度、目标角加速度与开火位；pitch 及其 V/A 在串口边界取反。失去控制目标时仍发送完整帧并将数值字段清零。TX 事件只表示本机完整写入串口，不代表下位机执行或确认。

`sentry_srm.yaml` 另设 `aim_bullet_speed_mps: 22.0`，在下位机弹速反馈异常期间让两个入口的 Aimer 和 Planner 始终使用该固定值；未配置此键的 `sentry.yaml` 继续使用串口反馈。测试入口 JSONL 的 `bullet_speed_mps`、`bullet_speed_valid` 保留原始反馈及其有效性，`aim_bullet_speed_mps`、`aim_bullet_speed_valid`、`aim_bullet_speed_from_config` 记录实际用于弹道的速度、有效性和来源；生产入口的 UDP 曲线也同时保留原始 `bullet_speed` 和使用的 `aim_bullet_speed_mps`。固定值只代替弹道计算输入，不改变 TX 和火控命令行开关。

UVL 使用像素坐标和弧度角。对观测灯条像素长度 `L`，噪声对角线为 `[(0.1²)/2, (0.2L)²/2, (0.2L)²/2, (0.3L)²/2]`；单根灯条使用同一套四维噪声。默认关联门限为长度相对误差 0.2、角度误差 0.2 rad、两端点误差和不超过预测灯条长度的 5 倍，可在 `configs/sentry.yaml` 调整。平移加速度噪声在目标车体系定义后旋转到世界系；普通目标使用 `qxyz_common`、`qyaw_common`，前哨站使用 `qxyz_output`、`qyaw_output`。半径过程噪声转换到当前物理状态 `[r, Δr]` 后保留两组半径的相关项。候选整车的创建与更新仍依赖完整装甲板观测。

### Aimer 单帧选板与飞行时间迭代

飞行时间求解首轮按首个预测命中时刻选择装甲板；同一次求解的后续迭代固定该板号，只更新这块板的预测位置并重算弹道，最终指令沿用该板号。下一帧仍按现有选板策略和跨帧锁重新判断。

`aim_lateral_velocity_tau_ms` 控制 Aimer 和 Planner 共用的瞄准副本的水平横向速度滤波，单位 ms，合法范围 0～500；未配置或设为 0 时关闭。`sentry_srm.yaml` 设为 100 ms，用图像时间计算指数滤波系数，保留车体中心的径向速度。滤波状态跨装甲板号切换延续；目标代数变化、时间倒退或相邻有效帧超过 150 ms 时重置。Tracker 后验、关联、观测噪声和 Shooter 使用原始目标。测试入口 JSONL/PlotJuggler 的 `tracker_vx_mps`、`tracker_vy_mps` 是原始后验，`aim_prediction_vx_mps`、`aim_prediction_vy_mps` 是瞄准副本；应同时对比 `aimer_yaw_deg`、`planner_target_yaw_deg` 和 `planner_tx_yaw_deg`。横向速度滤波会使真实横向平移的提前量略滞后，需在移动目标上无火控验证后再启用开火。

### TinyMPC 正则化代价与 Riccati 缓存

`tiny_setup()` 接收原始阶段代价 Q/R；Workspace 保存 Q/R + rho*I。Riccati 缓存构建接口也接收原始 Q/R，并在内部添加一次 rho*I，使缓存与 Workspace 使用相同的正则化代价。主 Yaw、主 Pitch 和 TX Yaw solver 共用这一初始化入口。

### 离线 settling 退出 A/B

`planner_reference_jsonl_replay` 的 `SETTLING_AB` 模式共用同一 Tracker 输入、Aimer 板号、主 Planner 结果和 80 ms 预览，分别连续推进两套 TX 状态与 ADMM 工作区。A 组沿用 TX 到 Planner 当前参考小于 `fire_thresh` 的退出条件；B 组仅在真实换板后的 settling 阶段，改用 TX 到当前新板弹道 yaw 小于同一阈值。初始建线的 settling 仍按原条件退出。两组开火门控均保持原样。

弹道参考对每块板固定 ID，按 `tx_prepare_steady_ns + 20 ms` 取 TX 轨迹时刻，再使用配置中的阻力、重力和弹速迭代预测命中时刻。最多迭代十次；若末轮角度有限，即使飞行时间尚未达到 1 ms 收敛条件，也使用末轮角度，并通过 `tx_settling_ballistic_fly_time_converged` 和 `tx_settling_ballistic_iterations` 单独记录。弹道不可解或结果非有限时，`tx_settling_ballistic_reference_valid=0`，B 组继续 settling。

JSONL 的 `ballistic_yaw_deg_by_armor` 与 `ballistic_hit_steady_ns_by_armor` 按模型板号排列；无有效解写 `null`。每组记录 TX 角、速度、加速度、阶段、退出标记、到 Planner 与弹道参考的误差，以及 TX MPC 求解状态。使用同一批 Aimer 换板事件逐次配对统计对准空窗、settling 时长和后段误差。

```bash
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/settling_exit_ab.jsonl \
  configs/sentry_srm.yaml SETTLING_AB
```

### 离线 settling 退出相对速度对照

`SETTLING_ABC` 在同一份逐帧输入和主 Planner 结果上运行 A、B，以及
5、10、15°/s 三套独立的 C 组 TX 状态。C 组仅在真实换板后的 settling
阶段，要求新板弹道 yaw 误差小于原 `fire_thresh`，且 TX 与该板弹道 yaw
的相对角速度绝对值小于本组门限。初始建线、跟板异常门、MPC 参数和开火
门控沿用原路径。

弹道角速度使用同一板号在 TX 取样时刻前后各 10 ms 的弹道 yaw 中心差分，
角差按最短弧处理；任一侧弹道参考无效时，C 组继续 settling。
JSONL 分别记录弹道角速度、退出相对速度、速度门结果，以及跟板阶段
0.5° 异常门的输入残差和触发标记。按同一批换板事件配对统计对准空窗、
settling 持续时间、退出后 100 ms 误差，并单列下次换板前仍未退出的事件。

```bash
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/settling_exit_abc.jsonl \
  configs/sentry_srm.yaml SETTLING_ABC
```

### 双 Yaw MPC 命令依赖回放

`DUAL_YAW_AB` 用相同逐帧输入运行完整主 Yaw 与跳过主 Yaw 的两个独立 Planner；两组分别维护 Pitch、TX MPC 和切板状态。B 组主 Yaw 状态码固定为 `-2`，无效的主 Yaw 数值写为 `null`，原开火门保持不变，因此 B 组开火始终为 false。每帧会对目标角、目标速度、选板序列和完整切板预览做有限值检查；首个参考不一致帧输出 `main_yaw_skip_reference_match=false frame=N` 并以状态码 3 退出。

```bash
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/dual_yaw_ab.jsonl \
  configs/sentry_srm.yaml DUAL_YAW_AB
```

JSONL 同时记录两组 TX yaw、TX MPC 求解状态、Pitch 输出和差值；该模式仅供离线依赖验证，不改变实机入口或生产开火门。

### 单 Yaw 离线集成 A/B

`SINGLE_YAW_OFFLINE_INTEGRATION` 将完整 Planner A 与跳过主 Yaw 求解的 Planner B 放在同一回放中。两组使用相同目标输入、同一帧反馈和相同选板预览，各自独立维护 TX、Pitch 与求解器状态；B 必须报告主 Yaw 已跳过、状态码 `-2`、迭代数 `0`，且原始 `Plan::fire` 为 false。每帧实际比较 Planner 参考和完整切板预览、TX/Pitch 输出、TX 执行路径、MPC 控制序列、求解状态及可用的 primal/dual residual。参考不匹配立即以状态码 3 退出，跳过契约失败以状态码 4 退出，首个控制/状态差异写入该帧后停止并以状态码 6 退出。

模式还分别计算 A 当前 Planner 门控与 B 基于 B 自身 TX/Pitch 的单 Yaw 候选门控，汇总完整门和 pre-feedback 门结果，并按 B 的 TX 执行路径统计候选及 B-only 帧。统计同时标出候选允许但 `plan.control=false` 的帧。所有门控仅用于 JSONL 诊断，不写入 `Plan::fire`，也不发送开火命令。六项 TX/Pitch 输出差值使用逐帧有效样本计算 P50/P95/max。

默认使用输入日志反馈。添加 `--gimbal-plant=1` 时，A 的 TX yaw 与 Pitch 命令驱动唯一 Plant，产生的同一份模拟反馈同时进入 A 和 B 的下一帧；B 的命令不会驱动 Plant，以便隔离主 Yaw 求解跳过对控制输出的影响。Plant 参数沿用 `GIMBAL_PLANT` 选项，仍是未按真机标定的仿真参数。

```bash
# 记录反馈，跑 se2 与 se
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/single_yaw_integration_se2.jsonl \
  configs/sentry_srm.yaml SINGLE_YAW_OFFLINE_INTEGRATION
./build/planner_reference_jsonl_replay \
  /home/ljq/se.jsonl /tmp/single_yaw_integration_se.jsonl \
  configs/sentry_srm.yaml SINGLE_YAW_OFFLINE_INTEGRATION

# 可选 Plant 闭环；A 驱动 Plant，反馈共享给 A/B
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/single_yaw_integration_plant.jsonl \
  configs/sentry_srm.yaml SINGLE_YAW_OFFLINE_INTEGRATION --gimbal-plant=1
```

末尾的 `single_yaw_offline_integration_summary` 汇总逐帧参考/跳过契约、输出一致性、门控结果、B-only TX 执行路径和差值分布。该模式只验证当前离线输入下的共享反馈控制等价性，不重跑视觉或 Tracker，也不改变生产门控、Planner 入口、配置或实机行为。

### 开火门控影子 A/B

`FIRE_GATE_SHADOW_AB` 只在离线回放中计算候选门控，始终保留主 Yaw 求解，且不写入或替换 `Plan::fire`。A 组记录当前 Planner 开火门；B 组只将联合求解收敛条件替换为 Pitch 求解成功，其余 Planner 门控保持一致。

为隔离反馈角度幅值门的影响，另外输出 `pre_feedback_angle_gate` A/B：两组仍要求反馈有效、TX 有效、板号相同、TX phase 为 0、没有突刺抑制、控制有效且参考误差低于 `fire_thresh`，但暂不应用反馈角度误差阈值。每帧记录全门与 pre-feedback 门的 A-only、B-only、双方允许和双方拒绝；B-only 另外按主 Yaw 状态及 TX 执行路径分类。`tx_execution_path` 区分反馈初始化、沿用上一条 TX 初始化、目标参考初始化、直接跟板、MPC 收敛、有限未收敛控制和非有限值减速回退；请求加速度、限幅结果和突刺标记用于检查候选命令。

命令级影子重新组合日志中的 `enable_fire`、装甲板选择、Sweep、Shooter、距离、帧新鲜度、Planner control 和候选门；发送候选再要求输入头中的 `enable_tx`。字段缺失时标记外部门数据不完整，不将其当作通过。影子候选只写 JSONL，不发送火控命令。该模式仍运行主 Yaw MPC，测试的是主 Yaw 收敛标志对候选门的影响；`enable_fire=0` 的日志仅能比较 Planner 和 pre-feedback 候选。

```bash
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/fire_gate_shadow_ab.jsonl \
  configs/sentry_srm.yaml FIRE_GATE_SHADOW_AB
```

输出每帧的 `fire_gate_shadow` 对象，并在 JSONL 末尾追加汇总事件 `fire_gate_shadow_summary`。初始建线的 timeline phase 保持现有行为，本模式只记录其执行来源，不调整状态机。

### 单 Yaw 开火门控影子回放

`SINGLE_YAW_GATE_SHADOW` 继续运行主 Yaw MPC，只计算候选单 Yaw 门控，不写入或替换 `Plan::fire`，也不改变 TX、Pitch 或生产开火行为。A 组使用现行 Planner 门控；B 组不依赖主 Yaw 收敛或旧 `plan.control` 总标志，要求 Pitch 求解成功且输出有限、目标参考与最终 TX 有限、执行路径为正常直接跟板或已收敛 TX MPC、TX phase 为 tracking、板号一致、无突刺、参考角误差通过，并保留反馈有效及反馈角误差门。

每帧同时记录完整反馈角门与暂不应用反馈角幅值阈值的 pre-feedback A/B。候选命令和发送字段是影子推演值；统计 `plan.control=false` 但候选允许的帧，避免将它们误读为当前控制路径可直接下发。初始化、有限未收敛 MPC、非有限回退和非 tracking 阶段均被候选拒绝，并按 `tx_execution_path` 汇总。工具还逐帧重建 `prepare_control_yaw()` 的现行 `plan.fire` 公式；可检查帧若不一致，会记录帧号和门控字段，并以状态码 5 结束。

```bash
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/single_yaw_gate_shadow.jsonl \
  configs/sentry_srm.yaml SINGLE_YAW_GATE_SHADOW
```

输出每帧的 `single_yaw_gate_shadow` 对象和末尾的 `single_yaw_gate_shadow_summary`，包括 A-only、B-only、双方允许/拒绝、B-only 的 TX 执行路径、主 Yaw 单独造成的 pre-feedback 拒绝、`plan.control=false` 候选通过数及 `plan.fire` 一致性核对。失能云台日志仅用于门控逻辑影子比较，不改变真实反馈角度检查。

### 离线 GimbalPlant 闭环回放

GIMBAL_PLANT 以首个有效帧的 RX yaw/pitch 初始化二轴 Plant，之后每帧先按 JSONL 的 Planner steady 时间推进 Plant，再将延迟、噪声和量化后的模拟角度反馈给 Planner。反馈角速度仍使用现有的相邻测量角差分和 20 ms 低通估算；Plant 真值角速度只写入标记为 diagnostic_only 的 JSONL 字段。TX yaw 与 Planner pitch 命令按发送时刻进入延迟队列，队列应用最新命令并零阶保持；Plant 使用 1 ms 半隐式积分、二阶伺服、加速度限幅和角速度限幅。

目标状态、Aimer 选板和逐帧时间仍来自输入 JSONL；本模式闭环的是 Planner/TX/Pitch 与云台 Plant，不重跑视觉检测和 Tracker。每帧 JSONL 的 gimbal_plant 记录模拟反馈、Plant 真值、命令误差、目标误差、tracking/switching 阶段及单 Yaw 开火门影子值；末尾 gimbal_plant_summary 汇总误差分布、模拟时间单调性、反馈恢复时间、A/B 完整门通过帧数和开火候选帧的目标误差。只计算影子门，不改变 Plan::fire 或发送任何开火命令。

默认模拟参数是 wn=14 rad/s、阻尼比 1.0、最大加速度 100 rad/s²、yaw 速度上限 360°/s、pitch 速度上限 180°/s、命令延迟 17 ms；反馈延迟、噪声、量化和丢帧默认关闭。上述动力学参数是扫描起点，不是实测云台参数。

先跑无噪声基准，再逐项运行慢响应、快响应、低 yaw 速度和高命令延迟组：

1. 基准：./build/planner_reference_jsonl_replay /home/ljq/se2.jsonl /tmp/gimbal_plant_base.jsonl configs/sentry_srm.yaml GIMBAL_PLANT --plant-natural-frequency-rad-s=14 --plant-damping-ratio=1 --plant-command-delay-ms=17 --plant-yaw-max-rate-deg-s=360 --plant-max-accel-rad-s2=100 --plant-feedback-delay-ms=0 --plant-feedback-noise-deg=0 --plant-feedback-quantization-deg=0 --plant-feedback-drop-every=0
2. 慢响应：同一命令改输出为 /tmp/gimbal_plant_slow.jsonl，并设 --plant-natural-frequency-rad-s=8。
3. 快响应：改输出为 /tmp/gimbal_plant_fast.jsonl，并设 --plant-natural-frequency-rad-s=20。
4. 低 yaw 速度：改输出为 /tmp/gimbal_plant_low_rate.jsonl，并设 --plant-yaw-max-rate-deg-s=180。
5. 高命令延迟：改输出为 /tmp/gimbal_plant_high_delay.jsonl，并设 --plant-command-delay-ms=30。

完成上述五组后，可用单独的压力组同时打开 5 ms 反馈延迟、0.05° 噪声、0.01° 量化和每 20 个样本丢 1 帧：./build/planner_reference_jsonl_replay /home/ljq/se2.jsonl /tmp/gimbal_plant_stress.jsonl configs/sentry_srm.yaml GIMBAL_PLANT --plant-natural-frequency-rad-s=14 --plant-command-delay-ms=17 --plant-yaw-max-rate-deg-s=360 --plant-feedback-delay-ms=5 --plant-feedback-noise-deg=0.05 --plant-feedback-quantization-deg=0.01 --plant-feedback-drop-every=20 --plant-random-seed=1。延迟、反馈噪声、编码器量化和周期性丢帧可分别用 --plant-feedback-delay-ms、--plant-feedback-noise-deg、--plant-feedback-quantization-deg、--plant-feedback-drop-every 扫描；--plant-random-seed 固定噪声序列。丢帧时 Planner 收到上一次模拟角度并保持现有速度估计，恢复后按两次有效测量的真实时间间隔估速；summary 的 feedback_recovery_time_ms 记录恢复间隔。

### 离线反馈时间对齐影子回放

`FEEDBACK_TIME_ALIGN_SHADOW` 在 `GimbalPlant` 闭环回放上并行计算当前门 A 与时间对齐门 B，不修改 `Plan::fire`、TX 命令或开火行为。A 使用 Planner 当前反馈角门结果；B 保留相同的主求解、TX 阶段、板号、突刺和参考角条件，只将反馈 yaw/pitch 按现有帧间差分及 20 ms 低通角速度外推到决策时刻。yaw 使用角度环绕；pitch 同样外推。

本轮统一 `t_reference = t_decision`。弹道瞄准角仍使用目标飞行时间预测，但飞行时间不当作扳机到弹丸发射延迟。由于当前没有已建模的发射执行延迟，`t_expected_fire` 保持为空。每帧记录反馈采样、决策、参考和 TX 准备时间，Plant 在同一决策时刻提供真值，用于统计预测误差、真实角度门误放/误拒及 A/B 结果。C 组不施加不确定性裕量；先积累无延迟、基准延迟、反馈延迟、噪声、量化和丢帧场景的误差分布，再决定裕量。

```bash
# 近理想：命令和反馈都无延迟，关闭测量扰动
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/feedback_align_ideal.jsonl \
  configs/sentry_srm.yaml FEEDBACK_TIME_ALIGN_SHADOW \
  --plant-command-delay-ms=0 --plant-feedback-delay-ms=0 \
  --plant-feedback-noise-deg=0 --plant-feedback-quantization-deg=0 \
  --plant-feedback-drop-every=0

# 基准：17 ms 命令延迟，反馈无延迟
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/feedback_align_base.jsonl \
  configs/sentry_srm.yaml FEEDBACK_TIME_ALIGN_SHADOW \
  --plant-natural-frequency-rad-s=14 --plant-command-delay-ms=17 \
  --plant-feedback-delay-ms=0 --plant-feedback-noise-deg=0 \
  --plant-feedback-quantization-deg=0 --plant-feedback-drop-every=0

# 反馈延迟：单独观察 10 ms 采样滞后
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/feedback_align_delay.jsonl \
  configs/sentry_srm.yaml FEEDBACK_TIME_ALIGN_SHADOW \
  --plant-natural-frequency-rad-s=14 --plant-command-delay-ms=17 \
  --plant-feedback-delay-ms=10 --plant-feedback-noise-deg=0 \
  --plant-feedback-quantization-deg=0 --plant-feedback-drop-every=0

# 压力组：5 ms 反馈延迟、噪声、量化和周期性丢帧
./build/planner_reference_jsonl_replay \
  /home/ljq/se2.jsonl /tmp/feedback_align_stress.jsonl \
  configs/sentry_srm.yaml FEEDBACK_TIME_ALIGN_SHADOW \
  --plant-natural-frequency-rad-s=14 --plant-command-delay-ms=17 \
  --plant-feedback-delay-ms=5 --plant-feedback-noise-deg=0.05 \
  --plant-feedback-quantization-deg=0.01 \
  --plant-feedback-drop-every=20 --plant-random-seed=1
```

每个文件末尾写入 `feedback_time_align_shadow_summary`，含 A/B 混淆统计、Plan.fire 重建一致性、预测角对 Plant 真值的 P50/P95/最大误差，以及反馈年龄分布。`aimer_fly_time_ms` 只作为弹道目标预测的诊断字段；它不参与 `t_expected_fire`。所有结果均为离线影子数据。

## 构建与运行

```bash
cmake -S . -B build -DSRM_VISION_ENABLE_ROS2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target sentry_multithread sentry_auto_aim_test auto_aim_model_test feedback_buffer_test gimbal_protocol_test planner_tx_gate_test -j4
ctest --test-dir build -R 'auto_aim_model_test|feedback_buffer_test|gimbal_protocol_test|planner_tx_gate_test' --output-on-failure
./build/sentry_auto_aim_test --debug-udp=1 --debug-jsonl=logs/sentry_auto_aim.jsonl configs/sentry.yaml
./build/sentry_auto_aim_test --enable-tx=1 configs/sentry.yaml
./build/sentry_auto_aim_test --enable-tx=1 --enable-fire=1 configs/sentry_srm.yaml
./build/sentry_multithread --enable-tx=1 --enable-fire=1 configs/sentry_srm.yaml
```

推理性能 A/B/C/D 使用相同输入条件分别运行：

```bash
./build/sentry_auto_aim_test --infer-workers=1 --infer-mode=latency --debug-jsonl=logs/perf_A.jsonl configs/sentry.yaml
./build/sentry_auto_aim_test --infer-workers=2 --infer-mode=latency --debug-jsonl=logs/perf_B.jsonl configs/sentry.yaml
./build/sentry_auto_aim_test --infer-workers=2 --infer-mode=throughput --debug-jsonl=logs/perf_C.jsonl configs/sentry.yaml
./build/sentry_auto_aim_test --infer-workers=3 --infer-mode=throughput --debug-jsonl=logs/perf_D.jsonl configs/sentry.yaml
```

各次运行结束时 JSONL 写入 `run_summary`，汇总端到命令就绪和端到 TX 返回的 P50/P95、Tracker 更新帧率、反馈插值间隔和各类丢帧。单路 latency 模式可用于其他 YOLO 后端；多路和 throughput 目前只为 YOLOv8 实现。

`sentry_auto_aim_test` 可用 `--record-video=<path>.avi` 异步录制主相机原始帧，并且必须同时启用 `--debug-jsonl=<path>.jsonl`。JSONL 的 `video_frame_index` 是该图像在 AVI 中的零起始帧号；`video_record_status` 为 `queued`、`queue_full`、`writer_failed` 或 `disabled`。录像队列上限为 8 帧，满时仅丢录像副本、不阻塞 Tracker/Aimer，丢弃帧的 JSONL 索引为空。`shutdown` 记录排队、写入、录像队列丢帧数量和写入错误。AVI 使用 MJPG 和 30 FPS 作为普通播放器的播放参数；离线回放必须按 JSONL 的 `frame`、`capture_steady_ns` 和 `video_frame_index` 对齐，不能用 AVI 标称帧率代替采集时间。JSONL 已包含配置快照、匹配云台姿态及反馈时间、检测端点、Tracker/Aimer 状态和诊断字段，因此不需要另存旧格式的姿态 TXT。

```bash
./build/sentry_auto_aim_test \
  --debug-jsonl=logs/replay.jsonl \
  --record-video=logs/replay.avi \
  configs/sentry_srm.yaml
```

`--show=1` 可显示检测与预测装甲板，需要图形界面。`--debug-udp` 向 Plotter 的 UDP 9870 端口发送逐帧标量曲线，包括 Tracker、UVL、Aimer、Planner 和延迟诊断；布尔值转为 0/1，数组、字符串和 steady_clock 纳秒时间仍只写入 JSONL。`frame_skipped=1` 标记因姿态反馈无效而跳过的帧，`skip_reason_code` 为 0（正常帧）、1（无有效反馈配对）或 2（处理开始时图像已过期）。JSONL 路径由操作者指定，日志不应提交到仓库。

`--show=1` 直接显示相机原始方向；绿色预测框使用与 UVL 关联相同的完整 SO(3) 装甲板姿态重投影。Tiny 数字分类器直接使用裁出的装甲图案，并按 `classifier_gamma` 执行 Gamma LUT；`sentry_srm.yaml` 的 Gamma 为 `0.5`，分类置信度阈值为 `0.7`。

JSONL 首行 `run_config` 保存本次 YAML 和命令行 `enable_tx`、`enable_fire`；`frame` 行包括 `capture_steady_ns`、`log_steady_ns`、Tracker 状态和代次、Aimer 选板、Planner 参考/MPC/TX 角、求解状态及残差、各开火门限、`tx_command_sent`、`tx_command_fire_flag` 和 `wire_trace_events`；结束行 `shutdown` 保存最终禁火 TX 事件。`wire_trace_events.kind` 为 `tx_target` 或 `rx_feedback`，时间均为主机 `steady_clock` 纳秒。事件队列最多 4096 条，丢弃数记录在 `wire_events_dropped`。

跨板分析应比较 `planner_target_yaw_deg`、`planner_yaw_deg`、`planner_tx_yaw_deg` 和实际下发的 `cmd_yaw_deg`，并结合 `aim_armor_id`、`planner_preview_switch_step`、`planner_tx_phase`、RX 反馈和 `wire_trace_events` 检查换板时序。未来板预览及逐 10 ms 的板号、角度、速度序列只在有效的 Planner 调用后生成。每块板被选中期间连续 `tx_fire=1` 且实际 TX 成功的帧构成开火请求窗口，换板、禁火或长时间断帧即结束窗口。当前协议的 RX 发射状态只有弹速，没有累计发弹数，因而 `actual_shot_count` 为 null；`tx_fire` 只代表请求，不能当作实际发弹。需要下位机或裁判系统新增实际计数反馈后才能评估真实弹频。

`tx_command_rate_hz` 是最近 1 秒成功写入的全部指令包数，包含禁火保位包；`tx_control_rate_hz` 只计其中 `control=true` 的自瞄控制包。两者自动进入 PlotJuggler UDP 标量曲线。启动后的首秒为统计窗口填充期；这些数值表示主机串口写入频率，不代表下位机实际接收频率或发弹频率。

`sentry_multithread` 使用独立周期 TX 线程：视觉帧以约 150 Hz 更新单槽最新命令，发送线程按 `gimbal_command_tx_hz`（配置为 1000 Hz）重复发送该命令，不会排队补发旧视觉帧。PlotJuggler 的 `tx_host_write_rate_hz`、`tx_host_control_write_rate_hz`、`tx_host_write_interval_ms`、`tx_last_*` 是主机串口写调用成功统计；`vision_command_update_rate_hz` 与 `tx_command_age_ms` 分别表示视觉命令更新频率及当前命令年龄，`tx_write_failures_total` 是累计写失败数。超过 `gimbal_command_timeout_ms` 未收到新视觉命令时，周期线程继续保留角度并清除开火位。主机 1 kHz 定时发送不等于下位机 1 kHz 收包：38 字节协议包若经过真实 115200 bit/s、8N1 UART，线速上限约 303 包/秒；USB CDC 适配器的波特率语义及实际接收能力需在下位机侧实测确认。

开启 `--debug-jsonl` 后，`detected_armor_count` 和 `detected_lightbar_count` 分别记录 Tracker 过滤前的整板和独立灯条检测数；原有 `detection_count` 是 Tracker 过滤后的整板数。`uvl_eligible_lightbar_count` 是去重前符合目标颜色的独立灯条数；`uvl_duplicate_lightbar_count` 是因与整板灯条像素重叠而剔除的数量。`observation_type` 按本帧提交的 UVL 因子标记为 `none`、`full_armor`、`single_lightbar` 或 `mixed`，不代表更新一定成功。`uvl_full_armor_factor_count` 按灯条计数，一块完整装甲板产生两个因子；`uvl_independent_factor_count` 是额外关联且未与整板灯条重复的独立灯条数。

`uvl_factor_trace` 逐因子记录来源、模型板号、左右侧、`residual_uvl=[角度(rad),中心u(px),中心v(px),长度(px)]` 和 `nis_prior`。残差与 NIS 使用更新前预测状态、该灯条原始 R 计算；诊断失败时两字段为 `null`。`tracker_x_pred_before_update` 是本帧预测后、观测更新前的 13 维状态，`tracker_x_after_update` 是本帧更新后的状态；没有已初始化目标时两者为 `null`。`uvl_trace_generation` 标明这份更新所属的目标代次，候选目标接管时可能与帧末 `tracker_generation` 不同。`uvl_update_attempted`、`uvl_update_accepted`、`update_reject_reason` 区分无关联、更新失败和成功更新。逐因子 NIS 只用于诊断，当前不会拒绝观测；灯条数量的逐帧变化也只能说明检测断续，不能单凭它证明二值化阈值是原因。

`association_model_candidates` 最多记录八个检测框与模型板号组合及其选择状态、图像代价和关联门诊断。`uvl_bar_observations` 记录实际送入滤波的各灯条来源、板号、左右侧和像素端点，可用于检查整板与独立灯条是否重复覆盖同一物理灯条。`nis_prior_joint` 使用 ESEKF 首轮线性化点的更新前联合残差与先验协方差计算，`nis_prior_joint_fail` 按对应观测维度的 95% 卡方门限标记；这两个字段用于诊断，不改变当前观测接受逻辑。原 `nis` 与 `nis_fail` 仍表示迭代末轮残差统计。

Plotter 使用 `planner_target_yaw_deg`、`planner_yaw_deg`、`planner_tx_yaw_deg`、`cmd_yaw_deg` 与 `rx_feedback_yaw_deg` 对比各环节；`gimbal_yaw_deg` 是图像时刻插值角，不能直接当作同一时刻的 RX。分析发送与反馈的时间关系应使用 JSONL 中的 TX/RX 事件时间戳。

### 两求解器真机禁火验证

`sentry_auto_aim_test` 默认使用 `three_solver`（主 Yaw、TX Yaw、Pitch），可通过 `--planner-mode=tx_pitch_only` 显式创建 TX Yaw 与 Pitch 两个求解器。两求解器模式要求 YAML 开启 `planner_switch_preview_tx_enabled: true`，并强制 `--enable-tx=1`、`--enable-fire=0` 和 `--debug-jsonl`；原始 `Plan::fire` 门控保持不变。主 Yaw 缺席时，已验证的目标参考入口继续提供控制，旧式 `plan(Target, bullet_speed)` 和居中诊断入口拒绝运行。默认模式和 `--planner-mode=three_solver` 都保留三求解器回退路径。

真机禁火试跑前物理禁用发射机构并移除弹丸，确认云台活动范围安全。两求解器运行命令：

```bash
./build/sentry_auto_aim_test \
  --planner-mode=tx_pitch_only --enable-tx=1 --enable-fire=0 \
  --debug-jsonl=logs/sentry_auto_aim_tx_pitch_only.jsonl \
  configs/sentry_srm.yaml
```

回退到三求解器：

```bash
./build/sentry_auto_aim_test \
  --planner-mode=three_solver --enable-tx=1 --enable-fire=0 \
  --debug-jsonl=logs/sentry_auto_aim_three_solver.jsonl \
  configs/sentry_srm.yaml
```

启动时会校验实际求解器分配；JSONL 首行记录模式和求解器布局，每帧记录主 Yaw 是否存在、是否跳过、Pitch/TX 求解状态以及 `tx_command_fire_flag` 和串口 wire trace。禁火运行要核对所有发送帧的火控位为零。

### 禁火云台扫动诊断

sentry_auto_aim_test 的 --gimbal-sweep=1 以启动时 RX 姿态为中心，让 yaw、pitch 按带四分之一周期相位差的小幅正弦轨迹扫动，并发送解析得到的角度、角速度和角加速度。RX pitch 在建立扫动中心时转换为视觉符号。默认振幅为 yaw 2°、pitch 1°，上限分别为 3°、2°；周期默认 8 s，允许 4～12 s；正弦段时长默认 32 s，至少两个周期且不超过 120 s。正弦段结束后，测试将 yaw 目标相对轨迹终点阶跃 5°，保持 2 s，阶跃段速度和加速度前馈为零。该模式必须同时指定 --enable-tx=1、--enable-fire=0、--debug-jsonl 和 --record-video，启动前检查云台处于 AUTO_AIM，并要求操作者输入 SWEEP。请先确认云台行程两侧有余量且扫动范围内无人或障碍物。

反馈配对丢失、图像过期、云台模式离开 AUTO_AIM 或正弦段加阶跃保持段结束时，程序发禁控禁火命令并停止扫动。退出和异常清理也会撤销控制。JSONL 的 gimbal_sweep_phase 区分 slow_sine 与 yaw_step_hold，gimbal_sweep_* 字段记录扫动参数、中心、经过时间和停止原因；cmd_*_vel_deg_s / cmd_*_acc_deg_s2 记录实际发送的轨迹导数，视频可按 video_frame_index 与同帧观测、反馈及创新量对齐。

扫动模式还会在实际命令发送后，用同一帧原始整板观测、图像时间戳和云台姿态运行一个不接收独立灯条的反事实 Tracker。tracker_center_yaw_no_independent_lightbar_deg 是该 Tracker 的中心 yaw；对应 valid 字段为 0 时角度写为 null。tracker_no_independent_lightbar_duration_ms 记录这项诊断的计算耗时。它会增加主机计算负载，但不延迟本帧已经发送的云台命令。该诊断模式只生成观测数据，不自动调整滤波参数。
