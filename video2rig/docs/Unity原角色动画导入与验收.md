# Unity 原角色动画 FBX：导入与验收

## 适用范围

同一份源 FBX：Unity 原角色不换模型，只给 Animator 增加动作。当前为 Generic 同骨架工作流，不是跨角色重定向。Unity 编辑器实际绑定尚未验证；Blender 往返通过不能替代本清单。

## 环境限制

专用导出当前只接受已验证的 Blender 4.0.2；针对该版本 FBX 导出器内部接口的补丁会在导出结束/异常时恢复。其他版本需要重新适配和回归，不应跳过版本检查。

## Studio 导出

1. 打开已生成的作品，选择“导出 → FBX → Unity 原角色”。
2. 首次验证使用“完整动画”“和视频一样”的帧率。完整动画是基线，先不要用稀疏关键帧判断兼容性。
3. 下载 `_unity.fbx`。它是仅骨架/动画 FBX，不含替换原角色所需的网格和材质。
4. 制作台显示的仍是制作坐标动画；原角色导出恢复源 FBX 的对象朝向，不代表制作台预览会一起变化。

## Unity 初次配置

1. 保留原角色 FBX、Prefab、Animator、导入 Scale Factor 和 Convert Units 等设置；不要给原 Prefab 手工补转90度来掩盖问题。
2. 将动画 FBX 放入独立的 Animations 文件夹，不覆盖原模型 FBX。
3. Rig 选择与原角色一致的 Generic。若工作流支持，Avatar Definition 使用 Copy From Other Avatar 并选原模型 Avatar；Root Node 与原模型采用相同设置。不能仅因为文件可导入就视为兼容。
4. Animation 页启用动画导入，第一次关闭动画压缩。记录 Resample Curves、Root Transform Rotation/Position、Bake Into Pose 的实际设置。
5. 将新 AnimationClip 放入测试 Animator Controller，让原 Prefab 播放。不要把导出骨架实例作为最终角色。
6. 先关闭 Apply Root Motion 检查姿势，再开启检查位移。源骨架如果有多个独立根骨，需要明确 Unity 提取哪个根的轨迹。

## 必须通过的检查

- 骨骼曲线路径能匹配原角色，动作不是只在导出骨架上可用。
- 零动作/静止片段不改变原模型姿势，不侧躺，不额外转90或180度。
- 单独抬一条手臂/腿时，轴向扭转正确，左右不交换，其他肢体不扭曲。
- 向前移动仍沿角色正前方；转身后轨迹与面朝方向合理。
- 根运动没有重复应用，也没有100倍或0.01倍的比例错误。
- 第一帧、最后一帧正确；T帧、fps帧率的有效时长为 (T-1)/fps 秒。
- 不改原 Prefab 的骨架 Transform、网格或材质也能播放。

通过后才开启生产动画压缩；再比较关键帧导出与完整动画，特别检查大角度转身和快速运动的中间姿势。稀疏欧拉曲线在 Unity 中的插值不保证与 Blender quaternion 插值逐子帧一致。

## 拒绝导出意味着什么

- SOURCE_RIG_MISMATCH / SOURCE_WORLD_MISMATCH：源 FBX 与制作时记录不同，或清理流程删除了影响原骨架的祖先变换。不要手改制作记录绕过验证；使用正确源文件重新准备角色。
- NON_RIGID_ROOT：源缩放与全局旋转组合产生无法用刚体通道精确表达的变换。需要在源角色中规范化绑定/缩放后重新准备，不能简单在 Unity 上补缩放。
- UNSUPPORTED_SOURCE_* / UNSUPPORTED_BONE_INHERITANCE：当前标准骨架求解不支持该父级/约束/继承方式，应单独适配。

如 Blender 导出成功但原角色播放不对，请保留源 FBX、新动画 FBX、Unity 版本、两个 FBX 的 Rig/Model/Animation 设置截图，以及原 Prefab 的骨架层级；不要先改骨骼来“试出能播放”的版本。
