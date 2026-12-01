# MotionBench · 本地动作评测工作台

在游戏角色骨骼上查看同一片段的评分、原始曲线、问题帧和修复建议。不需要连接训练服务器、GPU、云存储或在线 CDN。独立于原有 video2rig 工作台。

## 启动

在项目根目录（包含 `motionbench` 的目录），使用 Python 3.10+：

```powershell
python -m pip install -r motionbench/requirements.txt  # 仅缺依赖时
python -m motionbench.server --port 8790
```

打开 **http://127.0.0.1:8790/**。Windows 也可运行 `./motionbench/start.ps1`。端口占用时选另一个 `--port`；不要覆盖其他已运行的服务。本地规范页：**http://127.0.0.1:8790/spec**（源文档：[游戏动作评测规范](BENCHMARK.md)）。

## 试用路径（不用准备资产）

也可先打开 **http://127.0.0.1:8790/cases**。样本库含 12 段 BVH，保留原 7 段并加入 5 段可区分转轴、贴地换步与真滑的短腿对照。支持一键运行、打开逐帧报告或下载整个套件。新增的 [足地规则验证](http://127.0.0.1:8790/contact-validation) 对比同一采样的自动推断与作者标注，区分漏判、误锁和拒判。

1. 首页带一个真的合成评测：同一套 21 个关节的挥手动作和干净参考。带问题的版本在站立中平移、失去支撑，且第 53 帧手臂跳了一下。不是演示截图，也不是动捕真值。
2. 在「问题定位」点一个异常；骨架、时间轴和曲线同步跳到对应采样帧。可以逐帧、换镜头、切换信号，或与兼容的同步参考并看。
3. 在「导入动作」里下载 [含瑕疵动作](http://127.0.0.1:8790/api/examples/faulty.bvh) 和 [干净参考](http://127.0.0.1:8790/api/examples/clean.bvh)，分别作为主动作与可选参考导入。练习文件是厘米、Y-up、30 fps、地面 0 m。参考也可以单独作为候选测一次，再在「报告对比」选两份结果。
4. 使用自己的 BVH、FBX、GLB 或 glTF，分离资源与主文件一同选中；多动作的文件可选择片段。不带骨骼动画的模型、视频、Max 场景不在这个入口直接评分。Max 请导出骨骼动画；输入只有视频时先通过既有 video2rig 生成资产。
5. 设置物理尺度（**BVH 没有单位元数据**）、向上轴、采样率、用途、重力和地面。有意风格化与真正循环应主动标记。自动地面只适用于平地，不会从视频恢复地形。跨骨架/不同起点不要当配对真值；无适用证据显示 N/A。
6. 报告可导出 JSON，重新打开、删除，在人工复核区单独记结论、耗时、问题段。导出的是诊断结果，不是 FBX / Max 修复工具，不会修改源动画。

## v1.1：复核一个舞步，不改原动作或历史分

1. 打开一个报告，先用俯视和侧视逐帧判断实际期望支点，不用把整段舞步标成双脚着地。足地复核区的左右轨分别显示当前状态；未知不是离地。
2. 选左右脚及「踩实 / 转轴 / 主动滑动 / 摆动」，输入起止帧或直接取当前帧，指定踝标记或前掌/趾骨。对转身只检查选中的支点；若它真的在滑，即便脚在转也会扣分。主动滑行不按固定世界锚打分，不能当作无外力。
3. 复评会另存新报告。已保存资产由服务直接复用该报告的采样与参考，保留父子关系；新报告的人工修复结论不继承为“已确认”。可在历史/报告对比中查看变化。查看“标了多少足帧”和“实际评了多少足帧”，不要把几帧的局部结论当整段真值。
4. 旧报告仍使用其原始版本和分数。对照新旧报告，读问题窗与原始量，而不是把新版分数上升当成资产质量提升。

## 数据与范围

- 原始资产在浏览器本地解析；提交到**本机**的是规范化采样（含骨名、位置、旋转等）和设置，不是原始贴图或网格。后端在 `motionbench/data/` 用 SQLite 持久保存采样、参考、报告、人工复核。数据库不进 Git。可用 `MOTIONBENCH_DB` 切换文件。删除历史只删本地记录，不影响原资产。
- 运行时只绑定 `127.0.0.1`，无账号系统，不要当作多人/公网服务直接暴露。服务进程退出后可用上述命令重启，历史保留。
- 单个样本：3–1801 帧、2–256 个节点、帧×节点至多 150,000；请求体最多 40 MiB；本地历史上限 300 条。较长素材建议裁成语义片段、剔除无用骨或降低采样率。评分只覆盖可解析的骨骼运动和本次采样带宽。毫秒级冲击不应从低帧率视频强行复原。
- 无人工事件、力板、蒙皮与目标引擎回采时，不评真实肌肉力、真实单脚负荷、角色表演喜好或 Unity/UE 实装通过。分值和阈值是版本化的试用基线，生产使用前按规范做盲评与校准。

## 测试与接口

```powershell
python -m unittest discover -s motionbench/tests -p 'test_*.py' -v
node motionbench/tests/rig.mjs            # 可选：Node 22+，离线测试本地加载器
python -m motionbench.tests.check_suite_assets  # 5 个短腿 BVH 完整世界轨迹与作者基准逐点比较
python -m motionbench.build_release      # 可选：重新打包，不含用户历史或角色资产
```

原项目仓库内还可运行 `node motionbench/tests/rig.mjs --fixtures` 对 BVH/FBX/GLB 三份真实角色动画做回归（独立发行包不含这些角色）。

后端使用 FastAPI / NumPy / SQLite，前端 ES modules / three.js，本地发布的 third-party 许可与库同目录。`GET /api/demo` 返回可回放样例；`POST /api/evaluate` 接受 `{sample, settings, reference?}`，落盘后返回 `{id,report}`；`GET /api/reports` / `GET /api/reports/{id}` 读取报告，`POST /api/reports/{id}/rescore` 接受 `{settings}` 并创建保留原采样/参考的新版本（返回 `parentId`）；`settings.contactMode` 为 `auto` 或 `annotated`，`contactSpans` 每项为 `{side,state,anchor,start,end}`。`GET /api/contact-validation` 是只读的合成对照，`python -m motionbench.compare_contact OLD_ID NEW_ID` 可从本机数据库只读复核两份报告的足地证据和采样哈希。`PATCH /api/reports/{id}/review` 独立保存人工判断，`DELETE /api/reports/{id}` 删除。报告里有分项、适用权重、原始量、问题区间、曲线与覆盖信息；帧号为 0 起始、区间两端包含。
