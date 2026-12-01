# MuJoCo 接触精修 · 本地实验版

**结论：可以从真实的 video2rig 动作建立物理代理、修支撑片段、再写回原骨架；目前只适合另存对照，不应作为生产默认。** 两段实片的足部代理穿地都减少了，但可靠双视图上的拟合误差都增大。接触面、质量和摩擦是制作假设，不是视频测量。

## 运行

本命令在已有逐帧骨架解之后、变帧及稀疏打键之前运行。它不会启动 GPU、调用读取器、修改原片、变更 Web 默认或访问服务器。Python 数值阶段只需要 NumPy、SciPy 和原生 MuJoCo；不向 Blender 的 Python 安装这些包。

Windows PowerShell，从仓库根目录（本次已在 `work/.venv-mujoco` 建好隔离环境）：

```powershell
# 新机器只需执行一次；已有环境不要重建
python -m venv work/.venv-mujoco
$py = '.\work\.venv-mujoco\Scripts\python.exe'
& $py -m pip install -r video2rig/requirements-mujoco.txt
$env:PYTHONPATH = (Resolve-Path video2rig).Path

# PROJECT/out/SOURCE/motion.npz + PROJECT/rig.json；PROFILE.JSON 见下方
& $py -m v2r.cli physics PROJECT SOURCE --profile PROFILE.JSON --name RESULT_PREVIEW

# 需要贴图角色 FBX 再执行，使用新的输出名；原模型路径必须在本机有效
$env:V2R_BLENDER = 'C:\path\to\Blender 4.0.2\blender.exe'
& $py -m v2r.cli physics PROJECT SOURCE --profile PROFILE.JSON --name RESULT_BAKED --export
```

`--profile` 只接受下面的字段，不接受整份 benchmark 清单。可直接试[蜥蜴实测配置](../../work/mujoco_trial/paired_final/lizard/config.json)或[兔子实测配置](../../work/mujoco_trial/paired_final/rabbit/config.json)，**只匹配对应的同骨架同片段**。

```json
{
  "meters_per_unit": 1.0,
  "ground_z_m": 0.0019435883732512593,
  "total_mass_kg": 10.0,
  "friction": 0.8,
  "feet": {"ankle.L.tip": 0.037, "ankle.R.tip": 0.037, "wrist.L.tip": 0.035, "wrist.R.tip": 0.035},
  "contacts": [{"point": "ankle.L.tip", "start": 89, "end": 120, "state": "plant"}]
}
```

- `meters_per_unit` 是已准备好角色的**世界单位**相当于多少米，不是原 FBX 单位。角色矩阵里的 0.01 等缩放已经计入世界点，不能重复乘。地面是世界 **+Z 向上**的水平面；地面高度、球半径的单位都是米。`feet` 里的名字是**关键点名**，不一定是骨名。
- `plant` 是“这一标记点应在给定世界支点保持”的假设；帧号从 0 起，首尾包含。每个区间以原解中位 XY 为锚，落地球心目标是地面高度加半径。转脚时若只有前掌固定，不要标整个脚踝。主动滑动、移动平台、未知接触不要当作 `plant`。同足重叠区间、负尺寸、非有限数值和未知字段会被拒绝。
- 每帧只要至少有一个标注支点才允许改动；其他足球在这些帧可避地，但不会被钉住。所有未标帧逐值保留，空的 `contacts` 为精确 no-op。近地不等于承重，未标也不等于腾空。
- 新结果写入 `PROJECT/out/RESULT`：`motion.npz`（和原管线相同的根、局部旋转、关键点、帧率），`proxy.xml`（可独立打开的 MJCF），`physics.json`（对照、诊断、警示）和来源摘要。输入有读点时也保留原始读点副本。结果名不得覆盖已有目录。`--export` 在临时目录烘焙，并重新导入 FBX，检查层级、时基和每帧的蒙皮骨架标记点，通过才发布。这里的 FBX 是**带蒙皮的满帧参考**，不是少量 Max Biped 控制键或 Unity 实机验收。

## 物理到底参与了什么

1. **[角色代理](../v2r/mujoco_proxy.py)**。保留各骨静止姿态和活动骨局部旋转，将全部骨架根组合在一个自由根下。site 跟踪原 keypoint；短/非活动骨焊到最近的活动体。骨段胶囊按长度估算质量比例，归一到指定总质量；惯量是代理值。只有明确列出的足球与地面碰撞；没有全身网格碰撞、尾巴自碰、肌肉模型或力板数据。负缩放、剪切、非均匀尺度等不能可靠表示的输入拒绝。
2. **[接触求解](../v2r/mujoco_refine.py)**。使用 MuJoCo 的 FK、足点 Jacobian 和质量加权质心 Jacobian，联合优化标注时段的**世界根平移**和支点最近的两个活动关节（不足两个时只用实际可用的）。保持根旋转、其他局部通道、原骨长和时基；沿用 Euler 限位，限制每局部通道改动不超过 12°、根位移不超过 2.5% 角色尺寸。代价包含支点位置、避地、原三维姿势、修正量变化，以及有相机/读点时高支持投影的变化。此版保留原可见解，不重新识别或追逐所有原始错点。遇到锥限位动作或源解已越过硬 Euler 范围，明确拒绝而不悄悄裁剪。
3. **动力学参与优化，但不是完整动力学控制。** 连续有支撑的三帧上计算平地所需合接触力/体重：`a_com/g + [0,0,1]`。拉地或切向力超出 `μ × 正法向力` 的部分作为软代价。这是线动量的必要条件，不是转矩平衡，也不知道哪只脚承受了多少力。两段实片上合力锥超限 P90 原本就是 0；滑移改善不是已证明由这项约束带来的。
4. **[独立回放检查](../v2r/mujoco_diagnostics.py)**。报告在同一模型上给出 `mj_inverse` 的假想额外根力，以及 `mj_step` 的逐次单帧回放：从每个支撑内部样本独立重置，允许内部关节有界力矩跟踪，**自由根无施力**，比较下一帧质心与全部关键点并记录不稳定次数。它不是整段自主行走仿真、力矩真值或片段验收分。报告的退化警示只用于筛查，无警示也不代表通过。真实地面不平、模型尺度或质量错误、地面之外还有外力时，不用平地模型强行解释。

## 可复现的实片结果

A/B 使用相同原解、相机、读点、帧率、预先选定的支撑假设和世界单位。各角色都用 10 kg、μ=0.8 作建模假设；地面来自准备阶段的静止模型包围盒，足球半径由静止标记距地高度设定，并非测得的脚掌厚度。兔子使用归档的**全部 12 个未人工确认**的落脚候选；蜥蜴左后足使用既有双视图纹理近静止区间，不是踩地真值。

| 只评有支撑候选的帧，原版 → 精修 | 蜥蜴（121 帧中 32 帧） | 拉丁舞兔子（193 帧中 103 帧） |
|---|---:|---:|
| 支点相对各自段首的最大水平漂移；多段取各段中位数 | 22.31 → 1.52 mm | 23.33 → 7.10 mm；10 段改善、2 段变差 |
| 所列足球最大穿地深度 | 39.53 → 3.67 mm | 33.22 → 16.39 mm |
| 两侧都高支持的关节，重投影残差中位数 | 1.48 → 5.75 px | 2.77 → 5.45 px |
| 同一组关节的重投影残差 P90 | 2.63 → 8.12 px | 10.08 → 11.06 px |
| 单帧动力学回放：全部关键点下一帧 RMS 的 P90 | 10.72 → 7.87 mm | 9.96 → 11.19 mm |
| 单帧动力学回放：质心下一帧偏差 P90 | 2.88 → 7.29 mm | 9.33 → 9.95 mm |

蜥蜴不在候选窗的 89 帧、兔子的 90 帧，四个动作数组逐值未变。**蜥蜴左后脚尖在候选窗内没有任何一帧同时通过两视图 0.5 门槛**；像素数值衡量的是其他有支持部位，不能当作修准了这只脚的证据。兔子右脚 172–192 帧的漂移由 3.34 增至 7.98 mm；骨架里左/右小腿均非活动骨，难以独立调膝。下一轮应先标实际脚掌/前掌支点和接触类型，再限制单视图/全身偏移，尤其注意支撑窗进入/释放帧。

在蜥蜴第 88→89 帧（进入窗口）根参考点的相邻帧步长从 **0.28 增至 29.83 mm**。只看窗口内部漂移会漏掉这个跳变，暂不自动替换原解。完整图、输入身份、分母和复算命令见[实片 A/B 报告](../../work/mujoco_trial/paired_final/REPORT.md)。

**FBX 闭环。** 兔子用 Blender 4.0.2 烘焙并重新导入：176 根骨的名称和层级一致，5 个绑定网格，193 帧 / 24 fps（8 秒），43 个骨架标记逐帧回读的最大欧氏偏差为 1.31×10⁻⁶ 世界单位。[FBX 回读报告](../../work/mujoco_trial/rabbit_delivery/fbx_readback.json) · [带皮兔子预览 FBX](../../work/mujoco_trial/rabbit_delivery/rabbit_mujoco_checked.fbx)。排查中普通 FBX 写法曾出现约 0.080 世界单位偏差，虽然 Blender 场景内是对的；因此**仅在本实验的导出分支**复用了仓库的 4.0.2 稳定旋转写法，并加回读门禁。其他 Blender 版本的此项导出未支持，原有普通动画路径未改默认行为。

[蜥蜴逐帧结果](../../work/mujoco_trial/paired_final/lizard/metrics.json) · [第 102 帧原片叠图](../../work/mujoco_trial/paired_final/lizard/source_overlay.png) · [兔子逐段结果](../../work/mujoco_trial/paired_final/rabbit/metrics.json)。表中像素门槛要求两侧都合格；`physics.json` 另有**逐视图**门槛统计，分母不同。足球不是蒙皮脚底。单位和质量依据见同目录 assumptions 文件。

```powershell
# 回归与复跑（从仓库根）
& $py -m unittest discover -s video2rig/tools -p 'test_mujoco*.py' -v
# 仅下方基准绘图额外需要 Pillow，不是 physics 命令依赖
& $py -m pip install 'Pillow>=10.1'
& $py video2rig/tools/benchmark_mujoco.py --case both --audit-only
& $py video2rig/tools/benchmark_mujoco.py --case both --run my_new_ab --preview-glb
```

基准按哈希核对归档输入，使用新的输出目录。蜥蜴的带皮 GLB 是从已核对的同骨架模板制作的两份实验预览；它与兔子走 Blender 的通用 FBX 导出是不同验证。没有可用归档的机器仍能运行合成回归。未安装 MuJoCo 的机器可照常使用其他 video2rig 命令。
