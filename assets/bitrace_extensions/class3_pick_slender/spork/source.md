# 钛金属叉勺模型来源与当前处理结果

- 模型：spork
- 作者：200580（[Sketchfab 主页](https://sketchfab.com/200580)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/spork-999a8f02c1124b9f9ca4b403bd7dd4a1)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt`（无外部贴图）。

## 当前资产

用于类 3（`PressTilt` 可利用端处细长杠杆物体）扩展的 **弓背钛金属户外叉勺（Titanium Spork）**：

- **朝向与 BOG 翘头曲线塑形**：提取网格命名为 `Spork_vis`。长轴沿 X、宽度沿 Y、高度沿 Z；凹面勺腔朝 **+Z** 并置于 **−X 按压端**，细平柄贴地朝 **+X 抓取端**。原始模型尺幅 `152.06 × 29.77 × 3.96 mm`（几乎整支平铺无可用下压行程），已调标为 `L = 195.00 mm`、`Z × 0.78` 将扁平长柄保持在约 `4.0 mm` 厚度，并对前段 `42%`（`−X` 叉勺部）平滑叠加 `C¹` 二次上翘曲线 **`+9.5 mm`**，最终 **`195.00 × 38.17 × 11.22 mm`**。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **1,114 个顶点、1,428 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。
- **材质与导出**：赋予喷砂钛合金材质 `Spork_titanium`（RGB `(0.42, 0.45, 0.50)`）保存至 `spork.blend`，导出 `spork_visual.obj` 与 `spork_visual.mtl`。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`195.000 × 38.172 × 11.218 mm`，尺寸偏差 `0.00098 mm`），`1,428` 个三角面完整，双向最近顶点最大偏差 **`0.807 μm`**。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `195.00 × 38.17 × 11.22 mm`（与 Blender 偏差 `0.000089 mm`）、`1,428` 面。
- **PressTilt 自审几何实测（沿 X 八等分，`z_min = 0`）**：
  - 体积质心 `com_x = 0.498`，稳居直柄贴地支承区间 `[0.279, 1.000]` 内；
  - `+X` 直柄抓取区（`bins 5..7`）：宽 `12.8 mm`，`z_bot = 0.00..0.15 mm`、**顶高 `z_top = 4.12 mm`**（扁薄贴桌无法直接竖抓）；
  - `−X` 叉勺按压区（`bin 0`）：`z_bot = 4.70 mm`、顶高 `11.22 mm`；外侧 5% 叉尖 **`press_tip5_zbot = 7.54 mm`**，下压 `−X` 叉勺后绕颈肘支点（`0.279L`）可使 `+X` 细柄自然抬高 **`17.0 mm`**，`BOG_PASS = True`。接入仿真须用多凸块保留 `−X` 前倾上翘弧度。

## 署名说明

This work is based on "spork" (https://sketchfab.com/3d-models/spork-999a8f02c1124b9f9ca4b403bd7dd4a1) by 200580 (https://sketchfab.com/200580) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
