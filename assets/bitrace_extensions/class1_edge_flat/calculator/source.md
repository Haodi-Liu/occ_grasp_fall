# 计算器模型来源与当前处理结果

- 模型：Calculator 3D；作者：[Aashish_3D](https://sketchfab.com/Aashish_3D)。
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/calculator-3d-75a35d4786f74bcd9218c98e35d47132)。
- 许可：**CC BY 4.0**，依据原包 `license.txt` 和 `scene.gltf`。
- 下载日期：未记录；本地处理日期：2026-10-14。
- 原始文件：`scene.gltf`、`scene.bin`、`license.txt`，均保留原样。模型使用材质颜色和几何字面，不依赖图片贴图，因此没有 `textures/`。

## 当前资产

用于 `bimanual_pivot_calculator` 的**适度改为近方形的计算器实例**，由 Blender 4.5.0 处理：

- 保留全部外壳、背板、按键、显示区和文字；清除父级时保留世界变换，合并为一个 `Calculator_vis` Mesh。长边沿 X、宽度沿 Y，正面朝 +Z，屏幕位于 −X 端。
- 对齐后原尺寸约 `7.035803795 × 4.302471161 × 0.691297650` 个导入单位，原长宽比约 **1.64∶1**。以长边 200 mm 的等比缩放系数 `0.028426034299888516` 为基准，再对壳体、按键与屏幕施加平面比例 **X = 0.9、Y = 1.1447055593、Z = 1**。
- 最终 **X/Y/Z = 180 × 140 × 19.65085 mm**，长宽比约 **1.29∶1**。相对上述等比基准，长边缩短 10%、宽度增加约 14.47%；高度及各部位的相对高差保持等比基准，没有单独压薄、填平凹槽或添加支点。
- 白色文字按完整相连字形处理：字形中心随平面布局移动，字形内部 X/Y 都采用长轴缩放系数，保留字符原有宽高比；包含 32 个字形连通部分。原 UV、材质分区、按键排列和数字内容保留。
- Metric，Unit Scale = 1；Rotation = 0、Scale = 1、Location = 0；原点位于几何包围盒中心，不代表物理质心。
- 成品含 **14,305 个三角面、6 种材质**。主外壳为闭合实体；原有按键底部开口、单面字面及极细装饰线属于视觉结构，未强行封口。原包另有 12 条独立装饰线段，保留在 `.blend` / OBJ 中；CoppeliaSim 三角网格导入不显示这些线段。

## 文件与导入核验

- `calculator.blend` 只有 `Calculator_vis` 一个 Mesh，包含原 glTF 材质，没有场景相机、灯光、Empty 或外部贴图依赖。
- `calculator_visual.obj` / `calculator_visual.mtl`：Selected Only、UV、Normals、Materials、Triangulated Mesh、Scale = 1、Forward = Y、Up = Z。
- OBJ 顶点坐标保留十位小数，避免细小字面在坐标舍入时塌缩；已在 Blender 空场景回读，14,305 个三角面完整，无零面积三角面，顶点往返误差小于 0.001 μm。
- MTL 的 `Ka` 与 `Kd` 使用相同的原漫反射色，确保 CoppeliaSim 普通材质保留黑色机身、黑屏、橙键及白字；glTF 的金属度等 PBR 效果不完整保留。以后重新导出时，也应核对材质颜色和小字面是否完整。
- CoppeliaSim 4.1 默认网格导入与保留相同顶点的导入均已核验：尺寸 **180 × 140 × 19.65085 mm**，14,305 个三角面、6 个材质子件，颜色对应正确。

## 靠墙任务的几何检查

背面为连续平底，未发现独立支脚或展开支架；圆角、底边过渡、凹入的屏幕和键区高差均保留。19.65 mm 是整体包络高度，不是壳体壁厚。`bimanual_pivot_phone.ttm` 中原 `Phone` 物理体约 **221.66 × 103.77 × 12.77 mm**；本实例更短、更宽、总高更大。

本步完成资产整理与几何检查，尚未验证 WallLever 动作。接入时整个计算器按一个刚体处理；物理代理保留真实底边、侧壁和接触轮廓，文字不作为独立接触部件。自然落稳后检查侧边、键区是否提供直接抓取路径，再验证靠墙施力能产生倾转与抓取净空；不能靠删改真实支承、隐藏铰链、关闭墙面响应或允许手指穿透来满足条件。

## 原包署名

This work is based on "Calculator 3D" (https://sketchfab.com/3d-models/calculator-3d-75a35d4786f74bcd9218c98e35d47132) by Aashish_3D (https://sketchfab.com/Aashish_3D) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
