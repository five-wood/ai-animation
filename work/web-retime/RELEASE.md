# video2rig Web：换算帧率上线记录（2026-11-14）

## 功能

动画结果页新增「换算帧率」面板（例如 24 fps 视频 → 3ds Max 30 fps）：选目标帧率和锁定哪些关键帧，实时预览每个关键帧落在哪一帧、关键帧之间每段的快慢变化和冲突，提交后生成新结果（含 FBX/GLB/BVH），源结果不变。算法见 `video2rig/v2r/retime.py`。

## 服务器改动

- 后端：`web/server.py`（`70b273e1…`）新增预览接口和 `retime` 任务；`web/task_monitor.py`（`c6b8dd36…`）识别 `retime`。
- 算法：新增 `v2r/retime.py`（`529a5a4c…`）；`v2r/cli.py`（`a401bafc…`）= 线上原版 + `retime` 子命令，**未带上本地未提交的 GPU 保护 / `--spike-factor` 改动**。
- 前端：静态版本 `ui-v1-0db383345ba7`，入口 `index.html`（`2160b47c…`）。
- 部署前核对线上 `server.py`、`task_monitor.py`、`cli.py`、`index.html` 哈希与预检一致；空闲检查两次（Web 队列和命令行任务都为空）；`video2rig-web` 重启一次，新 PID `2032521`。
- 上一静态版本 `ui-v1-290ca5592cf5` 已移到备份的 `previous-static/`，公共路径 404。
- 没有改动任何项目数据、模型或服务配置。

## 验证

- 服务器隔离环境（`/tmp`，正式 Python 环境）：`test_retime` 14、`test_web_retime` 10、`test_web_keyframes` 23、`test_web_tasks` 6、`test_project_store` 7、`test_task_monitor` 28，全部通过。
- 用 `m11101_tex/ladingwu_temporal` 的副本跑完整命令（含 Blender 导出）：193 帧 @24 → 241 帧 @30，耗时 7.3 秒；32 个锁定帧的姿势与源逐位相同；导出的 FBX 在 Blender 里读回为 30 fps、241 个整数帧关键帧。生产源结果哈希不变。
- 线上浏览器：入口指向新版本，`m11101_tex / ladingwu_temporal` 打开面板后预览正常（34 个关键帧、33 段、可提交）。**线上没有点“生成”**，没有产生新结果。

## 回退（先确认没有任务在跑）

备份：`/data/video2rig/web-release-backups/ui-v1-0db383345ba7/`

1. 用备份里的 `web/server.py`、`web/task_monitor.py`、`v2r/cli.py`、`index.html` 覆盖线上文件；删除 `code/v2r/retime.py`（部署前不存在，见 `record.json`）；
2. 把 `previous-static/ui-v1-290ca5592cf5` 移回 `code/web/static/releases/`；
3. 重启一次 `video2rig-web`。

已生成的换算结果是数据，回退时不要删除。

---

## 8700（女娲-动作工坊）：导出时换算帧率（2026-11-14 14:48）

**功能**：制作台右栏“导出”新增“帧率（帧/秒）”下拉：和视频一样，或 30（3ds Max 默认）/ 25 / 24 / 60 / 50 / 48。选了不同帧率后显示：帧数变化（时长不变）、几个关键帧保留原姿势并落在整数帧上、关键帧太近被合并的位置、节奏变化，以及每个关键帧的新帧号。完整动画和只保留关键帧两种都支持；“最近的导出”列表显示帧率。

**改动**
- `studio/app.py`：新增 `GET /api/works/{id}/retime?fps=`（只预览）；`POST /api/works/{id}/exports` 支持 `fps` 和 `range: full`；导出时先用 `v2r/retime.py` 重新取样，再走原导出脚本。下载文件名带 `_30fps`。
- `studio/static/bench.js`、`app.css`，静态版本号 `?v=9` → `?v=10`。
- `v2r/retime.py`（`529a5a4c…` → 新版）：只新增 `resolve_collisions()`，8600 用到的函数不变，8600 没有重启。
- 部署前检查工坊空闲（无导出、关键帧任务、模型检查在跑）；`video2rig-studio` 重启一次，新 PID `2533533`；8600 不受影响。

**验证**
- 本地假引擎：`test_studio.py` 76 项全过（新增 13 项：预览、相同帧率、非法帧率、越权、30fps 关键帧导出、30fps 完整 BVH 导出、retime.json）。本地浏览器点击导出 30 fps 成功。
- 服务器隔离环境（作品 3 `st_w3_59abef` 的副本，正式 Python + Blender）：完整 FBX 7 秒，241 个整数帧、30 fps；只保留关键帧 FBX 3 秒，每根骨骼 34 个键、30 fps。生产作品文件哈希不变。
- 线上 8700：导出面板出现帧率下拉，选 30 后预览显示 “193 帧 → 241 帧……20 个关键帧保留原来的姿势”。线上未点导出。

**回退**：备份 `/data/video2rig/web-release-backups/studio-retime-20261114-144757/`（`studio.tgz`、`retime.py`）。`code/studio.prev` 是上一版：`cd /data/video2rig/code && rm -rf studio && mv studio.prev studio && systemctl restart video2rig-studio`。`retime.py` 可留新版（只多一个函数）。
