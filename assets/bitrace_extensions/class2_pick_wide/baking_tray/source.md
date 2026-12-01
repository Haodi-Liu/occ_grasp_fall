# 烤盘模型来源与当前处理结果

- 模型：Baking Tray
- 作者：markus.blend（[Sketchfab 主页](https://sketchfab.com/markus.blend)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/baking-tray-007d90e3303041abbf0b31de5bdfa2f9)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt`（无外部贴图）。

## 当前资产

用于类 2（`PressTilt` 可利用边缘的大面积物体）扩展的 **开槽宽沿烤盘（BakingTray）**：

- **朝向、尺度与 BOG 盘沿塑形**：合并提取网格命名为 `BakingTray_vis`，凹面向 **+Z**、平底朝 **−Z**，长边沿 X、短边沿 Y。原始模型尺寸为 `419.98 × 364.96 × 39.47 mm`，先按目标 `L = 220 mm, H = 16.0 mm`（`≤ 20 mm` 防垂直捏握高侧壁）缩放至 **`220.00 × 191.18 × 16.00 mm`**，再对下盘身区域（`z < 0.55H`）平滑施加 `0.86` 水平向内锥度收缩，确保底面支承明显小于外延开槽宽沿。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **16,665 个顶点、26,600 个三角面**（零面积面 = 0）；按重合顶点坐标焊缝检查，无开放边（`welded_open_edges = 0`）及非流形边。
- **材质与导出**：在 Blender 4.5.0 中新建搪瓷材质 `BakingTray_enamel`（Kd = `(0.14, 0.14, 0.16)`），保存至 `baking_tray.blend`；导出 `baking_tray_visual.obj` 与 `baking_tray_visual.mtl`（`Forward = Y`、`Up = Z`、`Scale = 1`、`Triangulated`）。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`220.000 × 191.178 × 16.000 mm`，尺寸偏差 `0.00083 mm`），`26,600` 个三角面完整，双向最近顶点最大偏差 **`0.835 μm`**。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入为单视觉实体（`26,600` 面），世界系尺寸 `220.00 × 191.18 × 16.00 mm`（与 Blender 偏差 `0.000056 mm`）。
- **PressTilt 自审几何实测**：
  - 底部支承比例 `sup_xy = (0.724, 0.689)`，外框 `220.0 × 191.2 mm >> 80 mm`（平放单臂无法跨盘抓握）；
  - 外侧 8% 盘沿初始底净空 `z_bot = 6.36–6.37 mm`（远小于 Panda 单指 `20 mm` 厚度），总高 `16.00 mm` 浅斜壁无法直接钳抓；
  - 按压一侧宽沿至触桌倾转 **`11.8°`** 时，对侧盘沿底部净空可升至 **`46.1 mm`**（宽松容纳下方手指完成抓取），`BOG_PASS = True`。接入仿真时须用多凸块组合保留底部内收梯台与外伸盘沿。

## 署名说明

This work is based on "Baking Tray" (https://sketchfab.com/3d-models/baking-tray-007d90e3303041abbf0b31de5bdfa2f9) by markus.blend (https://sketchfab.com/markus.blend) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
