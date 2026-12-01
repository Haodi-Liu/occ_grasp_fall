# 扁平球头撬棍模型来源与当前处理结果

- 模型：Ball-end pry bar
- 作者：jeanclaudedr（[Sketchfab 主页](https://sketchfab.com/jeanclaudedr)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/ball-end-pry-bar-813e9ee603de44ddb285569cf2186e84)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt`（无外部贴图）。

## 当前资产

用于类 3（`PressTilt` 可利用端处细长杠杆物体）扩展的 **扁平撬棍（Flat Pry Bar）**：

- **朝向与 BOG 塑形**：提取网格命名为 `PryBar_vis`。按类 3 对齐约定：长轴沿 X、宽度沿 Y、高度沿 Z；扁平直杆贴合 **−Z** 桌面，弯翘撬头朝 **+Z** 并置于 **−X 按压端**，平直杆身与末端球头置于 **+X 抓取端**。原始尺寸 `1898.84 × 149.75 × 260.55 mm`，先缩放到 **`L = 200.00 mm, Y × 1.15, Z × 0.54`**；进一步针对 `+X` 端（`x > 0.84L`）过厚球头在杆身中面附近平滑削薄约 `38%` 并将底面齐平至杆底 `z = 0`，消除原球头把中段直杆垫空的问题。最终 **`200.00 × 18.14 × 13.96 mm`**。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **13,899 个顶点、27,766 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。
- **材质与导出**：赋予锻钢材质 `PryBar_steel`（RGB `(0.38, 0.41, 0.46)`）保存至 `pry_bar.blend`，导出 `pry_bar_visual.obj` 与 `pry_bar_visual.mtl`。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`200.000 × 18.138 × 13.956 mm`，尺寸偏差 `0.00032 mm`），`27,766` 个三角面完整，双向最近顶点最大偏差 **`0.834 μm`**。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `200.00 × 18.14 × 13.96 mm`（与 Blender 偏差 `0.000030 mm`）、`27,766` 面。
- **PressTilt 自审几何实测（沿 X 八等分，`z_min = 0`）**：
  - 体积质心 `com_x = 0.449`，稳居底面支承区间 `[0.080, 0.994]` 内；
  - `+X` 抓取区（`bins 5..7`）：宽 `9.9–18.1 mm`，`z_bot = 0.01..0.32 mm`、**顶高 `z_top = 4.20 mm`**（完全平贴桌面且 `< 6.0 mm`，单臂顶抓可靠受阻）；
  - `−X` 弯撬头按压端：外侧 5% 撬尖净空 **`press_tip5_zbot = 4.55 mm`**（总高 `13.96 mm`），绕拐肘支点（`x ≈ 0.08L`）下压撬尖到底后，预估对侧杆柄抬升达 **`63.2 mm`**，`BOG_PASS = True`。接入仿真须用多凸块保住 `−X` 悬空翘头与直杆贴地支承。

## 署名说明

This work is based on "Ball-end pry bar" (https://sketchfab.com/3d-models/ball-end-pry-bar-813e9ee603de44ddb285569cf2186e84) by jeanclaudedr (https://sketchfab.com/jeanclaudedr) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
