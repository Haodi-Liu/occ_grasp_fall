# 平板电脑模型来源与当前处理结果

- 模型：HP_1800_Tablet_8GB_7（7 寸平板电脑，Google Scanned Objects）
- 来源：[mujoco_scanned_objects 仓库目录](https://github.com/kevinzakka/mujoco_scanned_objects/tree/main/models/HP_1800_Tablet_8GB_7)
- 许可：**CC BY 4.0**（Google Research Scanned Objects / kevinzakka 仓库归档），见同目录 `license.txt`
- 下载与处理日期：2026-11-20
- 原始文件（完整保留于 `raw/`）：`model.obj`、`texture.png`、`model.xml` 及 32 个预分解凸包碰撞子网格 `model_collision_0.obj` .. `model_collision_31.obj`（上游未提供 `model.mtl`）。

## 当前资产

用于类 1（`EdgeHang`）与类 4（`WallLever`）扁平物体扩展的 **平板电脑（Tablet）**：

- **网格抽取与朝向**：从 `raw/model.obj` 按 `Forward = Y`、`Up = Z`、`Scale = 1` 导入，对象命名为 `Tablet_vis`。利用 XY 最小外接矩形对齐，长边沿 X、短边沿 Y、正面蓝色屏幕朝 **+Z**、印有标识的白色平底背面朝 **−Z**。
- **尺度**：保持原物理扫描比例（等比例缩放系数 **`1.0`**），最终 **X/Y/Z = 193.41 × 125.81 × 13.21 mm**（长宽比约 **1.54∶1**），Metric，Unit Scale = 1，原点居中于几何包围盒中心 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **911 个顶点、1,652 个三角面**（零面积面 = 0）；按重合顶点坐标核对接缝后，无开放边（`welded_open_edges = 0`）及严格非流形边。
- **材质与导出**：从 `raw/texture.png` 复制生成 `textures/tablet_baseColor.png`（1024×1024），在 Blender 4.5.0 中新建 `Tablet_mat` 绑定漫反射贴图并打包至 `tablet.blend`。按 `Selected Only`、`UV`、`Normals`、`Materials`、`Triangulated Mesh`、`Scale = 1`、`Forward = Y`、`Up = Z`、`Path Mode = Relative` 导出 `tablet_visual.obj` 与 `tablet_visual.mtl`（相对引用 `textures/tablet_baseColor.png`）。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`193.410 × 125.814 × 13.206 mm`，尺寸最大偏差 `0.00037 mm`），1,652 个三角面完整，双向最近顶点最大偏差 **`0.690 μm`**。多视角 Cycles 渲染（`TOP/+Z`、`BOTTOM/−Z`、`SIDE`、`ISO`）确认正面屏幕朝 +Z、背面标识朝 −Z。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)`（与桌面基准 `board_visual.obj` 一致）成功导入，世界系尺寸 `193.41 × 125.81 × 13.21 mm`（与 Blender 偏差 `0.0001 mm`）、1,652 个三角面、材质贴图正常加载（纹理分辨率 `512 × 512`）。
- **直抓受阻核查**：平面长宽 `193.4 × 125.8 mm` 均远超 Panda 夹爪 `80 mm` 最大开口，背面连续平直、无孔无突出把手，自然平放时单臂无法直接抓取；可直接复用 `raw/model_collision_0..31.obj` 或新建贴合凸体作碰撞代理 `Tablet_phy`。

## 署名说明

This work is based on "HP_1800_Tablet_8GB_7" from Google Scanned Objects (via kevinzakka/mujoco_scanned_objects: https://github.com/kevinzakka/mujoco_scanned_objects/tree/main/models/HP_1800_Tablet_8GB_7) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
