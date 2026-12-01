# 浅烤馅饼铁盘模型来源与当前处理结果

- 模型：S Toy Pie Tin
- 作者：DANIEL 2（[Sketchfab 主页](https://sketchfab.com/danielsouzabarbosadasilva078)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/s-toy-pie-tin-26a16057fe5c46e88565d7d11e5e88e2)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt` 及 `raw/textures/` 下的原始贴图。

## 当前资产

用于类 2（`PressTilt` 可利用边缘的大面积物体）候选评估的 **压浅型圆派烤盘（Shallow Pie Tin）**：

- **朝向与关键 BOG 压浅改造**：提取网格命名为 `PieTin_vis`，确认凹面朝 **+Z**、平底朝 **−Z**。原始模型尺度为 `1378.60 × 1378.60 × 257.29 mm`（原始高径比 `H/D = 0.187` 过深，若等比缩放则高壁达 `~33 mm` 导致顶部直接可抓）。为此施加非等比 BOG 压浅调整：**`176.00 × 176.00 × 14.50 mm`**（`H/D = 0.082`，真实薄款浅挞盘/派盘形态）。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验与原始破洞记录**：含 **784 个顶点、680 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。**重要外观与几何提示**：原作者在盘底偏心处（半径 `r ≤ 45 mm` 内部区域）制作了一处面积约 `25 × 15 mm` 的**锈蚀穿透破洞**（内部 441 点 XY 射线采样有 17 点无三角面穿过，因内环已双面封边故 `open=0`）。该特征已在 [preview.png](./preview.png) 如实呈现，供用户第 2 类 `7 选 6` 淘汰环节参考。
- **材质与导出**：整理 `textures/pie_tin_baseColor.png` 与 `textures/pie_tin_normal.png` 并打包至 `pie_tin.blend`，导出 `pie_tin_visual.obj` 与 `pie_tin_visual.mtl`（`Path Mode = Relative`）。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`176.000 × 176.000 × 14.500 mm`，尺寸偏差 `0.00012 mm`），`680` 个三角面完整，双向最近顶点最大偏差 **`0.852 μm`**。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `176.00 × 176.00 × 14.50 mm`（与 Blender 偏差 `0.0000075 mm`）、`680` 面、锈迹金属贴图正常加载（`512 × 512`）。
- **PressTilt 自审几何实测**：
  - 底部支承比例 `sup_xy = (0.778, 0.778)`，外径 `176.0 mm >> 80 mm`（中间小锈孔宽度远不足以让双手指从底面进入）；
  - 外侧 8% 外缘初始底净空 `7.85 mm`（远小于 Panda 单指 `20 mm` 厚度），总高 `14.50 mm` 浅斜壁防垂直捏握；
  - 按压一侧外沿倾转 **`21.9°`** 后，对侧盘沿底部净空可达 **`70.6 mm`**，`BOG_PASS = True`。
  - **淘汰建议**：虽然几何满足 `PressTilt`，但因存在底面锈穿孔洞且类别 2 已达 7 个候选（包含基准 `plate` 与 `tray` 之外共 5 扩展件），**建议作为类别 2（7 → 6）的首选淘汰对象**。

## 署名说明

This work is based on "S Toy Pie Tin" (https://sketchfab.com/3d-models/s-toy-pie-tin-26a16057fe5c46e88565d7d11e5e88e2) by DANIEL 2 (https://sketchfab.com/danielsouzabarbosadasilva078) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
