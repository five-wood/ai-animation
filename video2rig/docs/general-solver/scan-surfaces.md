# 已实现：不依赖身体部位名称的只读表面扫描

这是 M0/M1 的**几何子集**，不是自动修复器。输入一个带动画的角色文件，逐个取原生帧的实际蒙皮顶点，找出穿过彼此的三角面及其持续时段。不接收骨名列表、指定碰撞对、帧段、手工支撑、相机红框，也不从文件名选择算法。名字仍用于 Blender 正常解析蒙皮绑定和结果显示。**没有任何自动改动画的输出，也不根据“没有报错”给角色发合格证。**

## 用法

Windows PowerShell，从仓库根目录；CPU 即可，无需 MuJoCo、torch、GPU、读取器或重训。需要可运行的 Blender，本次核验版本为 4.0.2。

```powershell
$env:PYTHONPATH = (Resolve-Path video2rig).Path
$blender = (Resolve-Path 'work/.venv-mujoco/portable-blender/blender-4.0.2-windows-x64/blender.exe').Path
# 换为你自己的带动作 FBX 或 .blend；不要给原源文件的目录起同一个输出名
python -m v2r.cli scan-surfaces 'work/mujoco_trial/rabbit_delivery/rabbit_mujoco_checked.fbx' --out 'work/audit_new' --blender $blender
```

Linux 可用 `PYTHONPATH=video2rig V2R_BLENDER=/实际路径/blender python -m v2r.cli scan-surfaces /实际路径/animated.fbx --out work/audit_new`。不传 `--blender` 时使用既有 `V2R_BLENDER`。

1. **打开输出中的 `review.html`，在页面里直接看图。** 顶部有“全身定位、正面局部、侧面局部”，拖时间轴、输入 0 基源帧或单击前/后帧更新三幅图。点面区组看该组当帧的所有匹配事件，点某一事件只看它，点“看代表帧”才跳到该事件的代表姿态；主动切到事件区间以外不会借用其他帧的交线。可开关面区和交线/包含点。严格包含用点表示，不画假线；无命中帧仅显示当帧姿态。保留按类别、名称、事件 ID 和当前帧筛选，原始记录无删减。
2. **[这次的兔子页面](../../../work/surface_scan_verified/character_full/review.html)** 默认打开第 16 源帧、实际贴图和历史独立复核的 114 条交线。该书签仅在这一帧使用原裁判子集；前后帧显示关联面区在各自帧的真实记录。正面底片来自已验证的同机位修后动画；侧面是同一帧的原生几何正投影，不是第二台实拍相机。其他资产没有标定底片时用几何视图，不会借兔子素材。页面是单文件，直接本机打开，无需网络/Blender；在支持 `DecompressionStream('gzip')` 的现代浏览器中使用。全部帧内嵌会增加文件体积，按帧解压、缓存最近帧。显示量化误差不用于判断碰撞。排序依据是峰值见证材料点在绑姿时的间距占资产尺寸的比例，**不是穿入深度或修复优先级真值**。

   **可选导出静态图**：仍可用下面命令另外保存全身定位 + 两方向局部 SVG；一般审阅不必运行该命令。末尾源帧可选。

```powershell
$view = (Resolve-Path video2rig/v2r/blender/view_scan_event.py).Path
# 用本次已核对的真实例子；也可将四个参数换成你的资产、扫描目录、事件 ID 和新图路径
$asset = (Resolve-Path work/.venv-mujoco/verify-rabbit-project/out/rabbit_mujoco_checked/rabbit_mujoco_checked.blend).Path
$audit = (Resolve-Path work/surface_scan_verified/character_full).Path
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python $view -- $asset $audit e002209 work/event_detail_new.svg 16
```

   **给已有数值扫描补回逐帧审阅页**：使用与该扫描一致的原生资产（默认取资产清单记录的路径；已迁移可加 `--asset`）。下面只更新原 `review.html`，不重扫、不改扫描证据或动画；去掉 `--replace` 并指定新的 `--out ...html` 可并存两份。几何版对全部角色通用。对本次兔子复现带皮底片和第 16 帧书签，可选先用带 OpenCV 的 Python 运行 `video2rig/tools/prepare_rabbit_review_images.py --out 临时新路径.json`，再给下面的命令附加 `--extras 临时新路径.json`；它仅用于已验证的这份案例，不是新增角色前提。

```powershell
python -m v2r.scan_review work/surface_scan_verified/character_full --blender $blender --replace
```

3. **需要追溯**：`asset.json` / `topology.npz` 包含绑定、关节图、刚性附件、原始面和角点映射、未截断的权重以及能力限制；`events.json` 遵守[事件契约](constraint-event.schema.json)，每条都链接 `witnesses.json` 的证据及源帧区间。`samples/NNNNNN.npz` 保留全部命中面 ID 对、实际世界交线两端和绑定比对类（0 新，1 变化，2 已有）；闭体包含另存各帧 `containments`，不是交线。面索引只在该指纹资产内有意义；同一片折叠碰到自己时，两面分别编为两个可追溯的单面子片，不以“同骨”忽略。
4. 完成后才发布 `scan.json`，其中有覆盖、单位、类别计数和耗时；`run.json` / `policy.json` 记录源文件、求值轨迹、编译器与策略指纹。源文件和旧结果不能被覆盖。超预算、数据不支持或回采错误只留下 `failure.json` 和日志，不会写“成功”或用部分帧冒充完整扫描。

## 如何区分几何事实和制作问题

- **独立绑姿。** [原生适配器](../../v2r/blender/scan_asset.py)在私有场景使用骨架 REST 与绑定网格，不以动画首帧当中性姿态。保留所有与角色有明确从属关系的网格和原始权重；不按名字挑最大根，不误删胸前装备。未绑定环境单列。每帧验证实际网格顶点数、原始多边形顶点/角点顺序和坐标；n-gon 固定绑定姿态的对角剖分，并说明这一表示限制。
- **几何内核。** [双精度 BVH 与窄相](../../v2r/surface_crossings.py#L211-L232)枚举所有非退化面闭包围盒的候选，再要求两面真实跨过对方的平面、交线有正长度且中点在两面内部。同网格、同载骨或只共享一个顶点都不能吞掉真正的交叉；纯共边、纯相切、共面重合不当作横穿。舍入尺度附近的情况不保证判开，逐帧报告退化面数。默认预算每个采样 120 万对宽相候选，超过即失败，而非静默截断。
- **绑定时的交叉不等于许可。** [事件聚合](../../v2r/general_scan.py)按原生三角面 ID 对比绑姿。即使面 ID 相同，也比较交线材料坐标和长度：相同交叉随整个角色平移不是新问题，材料点或长度显著变化仍报变化。未确定设计意图的绑定交叉输出 `unknown/abstain`，仍能查阅。绑定夹层在运动时切换到相邻面 ID，可能报大量“新出现”；不据此判罚。交线总长/三角面对数不是穿透深度或事故数。
- **有限的闭体包含。** [凸壳检查](../../v2r/solid_probe.py)只在单一网格构成连通、定向、闭合且通过各面半空间凸性检查，并在运算预算内时，才可证明另一完整网格严格处于其内部。此时没有交线也能出证据。开口衣物、非凸/多壳/大网格不报假深度，未覆盖原因逐网格记录；包住内部配件也不一定是动画错误。

## 当前能力边界

- **只查源帧，不承诺帧间连续检测。** 一帧在薄片前、一帧已穿到背后，两个端点都没有交叉时可能漏报。无事件状态叫 `no_sampled_findings`，不是 `no_collision`。自碰诊断还不区分足底承重、前掌转轴、主动滑行，更不会强行锁脚。
- 首版要求单场景、单活动角色骨架、有明确可回采的动作。拓扑变化、自由布料、形态键、含糊的多 take/NLA、外部驱动、不能独立还原世界绑姿的动态对象层变换、镜像/剪切等不静默当成功。FBX 结果只代表 Blender 原生导入后的动画，不等于 Max 或 Unity 的实际求值。全部坐标以源世界单位记录；不知道比例就不称毫米。
- 这是一条**几何检测**路径，不使用图像/动力学恢复姿势。干涉部位将来用什么关节、往哪侧退出、是否有意触碰都不是这一版的输出。先在留出角色上取得有意义的区域级误报/漏报、误锁与人工筛查成本，再考虑 M2。

## 验证与复现

[本次实测报告](../../../work/surface_scan_verified/REPORT.md) · [兔子离线审阅页](../../../work/surface_scan_verified/character_full/review.html) · [四足角色审阅页](../../../work/surface_scan_verified/four_foot_full/review.html) · [六肢受控夹具](../../../work/surface_scan_verified/six_full/review.html)。原始资产缺失的检出不会用演示图冒充结果；下列纯几何与 Blender 生成的小夹具不依赖归档兔子。

```powershell
python video2rig/tools/test_surface_crossings.py
python video2rig/tools/test_general_scan.py
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python video2rig/tools/test_scan_asset.py
```

带归档资产可整套复跑（输出名必须空闲；`$scene` 必须是与历史证据同一份已核验的兔子 `.blend`）：

```powershell
$p = 'work/my_scan_pilot'
$scene = 'work/.venv-mujoco/verify-rabbit-project/out/rabbit_mujoco_checked/rabbit_mujoco_checked.blend'
$cases = (Resolve-Path video2rig/tools/surface_scan_cases.py).Path
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python $cases -- make "$p/fixture/six_appendages.blend"
& $blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python $cases -- anonymize $scene "$p/fixture/opaque_scene.blend" "$p/grader/private_map.json"
python -m v2r.cli scan-surfaces $scene --out "$p/character_full" --blender $blender
python -m v2r.cli scan-surfaces "$p/fixture/opaque_scene.blend" --out "$p/opaque_full" --blender $blender
python -m v2r.cli scan-surfaces "$p/fixture/six_appendages.blend" --out "$p/six_full" --blender $blender
# 到此才解盲。两次扫描从未收到改名表、按骨权重选的局部面、历史帧段或相机红框。
& $blender -b $scene --disable-autoexec --python-exit-code 1 --python video2rig/tools/replay_surface_scan_oracle.py -- $p
python video2rig/tools/grade_surface_scan.py $p --out "$p/validation"
# 可选：需 OpenCV 和 Pillow；只用已有试验底片做裁判叠图，不是扫描依赖
python video2rig/tools/draw_surface_scan_case.py "$p/validation" --out "$p/validation/rabbit_frame_16.png"
```
