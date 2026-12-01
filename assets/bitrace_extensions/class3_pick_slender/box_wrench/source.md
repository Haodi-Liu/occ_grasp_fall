# 浅 U 形偏移双梅花扳手模型来源与当前处理结果

- 模型：Tools / Box Wrench Tool
- 作者：ROY（[Sketchfab 主页](https://sketchfab.com/roy.gearloft.in)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/tools-box-wrench-tool-e64814cd71114a469fca8b6c12567fae)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt`（无外部贴图）。

## 当前资产

用于类 3（`PressTilt` 可利用端处细长杠杆物体）扩展的 **浅对称 U 形双头梅花扳手（Offset Box Wrench）**：

- **朝向与重大对称 U 形重塑**：提取网格命名为 `BoxWrench_vis`。原始资产尺度 `39.14 × 79.55 × 326.92 mm` 为极其夸张的 45° 深 S 形曲柄结构（翘起近 `48.7 mm`，单臂直接可捏且一端压地另端高翘不合理）。为此将其重塑为工业上真实的**15° 浅偏移双头梅花扳手**：先将长轴定标至 `L = 200.00 mm` 并调平中段直杆；沿 X 提取 `1 mm` 步长高度包络并去除 S 弯，改为从中心两侧 `|x| > 48 mm` 平滑上翘的对称 U 形轮廓（`z_tgt = 8.5 mm` 中心线抬升与局部截面压缩），令两端梅花环均稳健悬离桌面、而长达 ~100 mm 的中段直杆平贴桌面。最终 **`200.00 × 23.95 × 16.62 mm`**。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **11,337 个顶点、21,760 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。
- **材质与导出**：赋予铬钒钢材质 `BoxWrench_chrome`（RGB `(0.46, 0.49, 0.54)`）保存至 `box_wrench.blend`，导出 `box_wrench_visual.obj` 与 `box_wrench_visual.mtl`。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`200.000 × 23.946 × 16.616 mm`，尺寸偏差 `0.00082 mm`），`21,760` 个三角面完整，双向最近顶点最大偏差 **`0.856 μm`**。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `200.00 × 23.95 × 16.62 mm`（与 Blender 偏差 `0.00012 mm`）、`21,760` 面。
- **PressTilt 自审几何实测（沿 X 八等分，`z_min = 0`）**：
  - 体积质心 `com_x = 0.535`，位于中段直杆底面支承区间 `[0.244, 0.764]` 中心；
  - **中段直杆抓取区**（`bins 2..5`，`−50 mm .. +50 mm`）：宽 **`9.6–11.4 mm`**，`z_bot = 0.00–0.01 mm`、**顶高 `z_top = 4.45–5.10 mm`**（完全平贴桌面，单臂无法从正上方竖抓）；
  - **双侧上翘梅花环按压区**：左端 `bin 0` `z = 5.80..14.98 mm`（最外 5% 翘环底净空 **`7.80 mm`**），右端 `bin 7` `z = 5.96..16.62 mm`；由于完全对称，双臂无论下压左环还是右环均可绕对称肘点撬起整个直杆抓取段（预估 **`21.5 mm`** 抬升量），`BOG_PASS = True`。接入仿真须用多凸块保留两端梅花环下方的悬空通道。

## 署名说明

This work is based on "Tools / Box Wrench Tool" (https://sketchfab.com/3d-models/tools-box-wrench-tool-e64814cd71114a469fca8b6c12567fae) by ROY (https://sketchfab.com/roy.gearloft.in) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
