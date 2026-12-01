# 木柄奶酪刨刀模型来源与当前处理结果

- 模型：Ostehøvel
- 作者：Besart Ademi（[Sketchfab 主页](https://sketchfab.com/besartademi8)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/ostehvel-13b1bbea3be14431a3f872364a44a8dc)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt` 及 `raw/textures/` 下的木柄/金属刀片贴图。

## 当前资产

用于类 3（`PressTilt` 可利用端处细长杠杆物体，**Held-out** 零样本泛化测试集）的 **木柄奶酪切片铲/刨刀（Cheese Slicer / Ostehøvel）**：

- **合并、朝向与真鹅颈弯角修复（BOG 关键塑形）**：将原始木柄（`H__ndtak`）与不锈钢铲刀（`H__velen`）合并为单对象 `Ostehovel_vis`；长轴沿 X、宽度沿 Y、高度沿 Z，平直木柄面向 **−Z** 置 **+X 抓取端**，宽扁切片刀头向 **+Z** 仰起置 **−X 按压端**。原始尺寸 `581.46 × 98.25 × 2000.00 mm` 缩放至 `L = 200.00 mm`，Z 向施加 `0.62` 系数将木柄压薄至 **`5.66 mm`**（`< 6.0 mm` 防直抓）；为符合真实北欧奶酪铲形态并避免刀片后沿提前触桌锁死倾角，在 `6 mm` 细钢颈段（`0.38L..0.50L`，宽约 `24 mm`）上精确施加 **C¹ 连续鹅颈折弯（`4.5 mm` 平滑阶梯抬升 + `8.5°` 刀面仰角过渡，刀身平面 `x < 0.38L` 保持刚直仰起、木柄 `x ≥ 0.50L` 完全平贴桌面）**。最终 **`200.00 × 58.15 × 23.68 mm`**。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **750 个顶点、812 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。
- **材质与导出**：整理 `textures/ostehovel_handle_baseColor.png`、`textures/ostehovel_handle_normal.png`、`textures/ostehovel_blade_normal.png`；剔除多余纹理节点并以拉丝金属与木纹材质保存至 `ostehovel.blend`，导出 `ostehovel_visual.obj` 与 `ostehovel_visual.mtl`（`Path Mode = Relative`）。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`200.000 × 58.146 × 23.682 mm`，尺寸偏差 `0.00061 mm`），`812` 个三角面完整，双向最近顶点最大偏差 **`0.836 μm`**；多视角渲染确认鹅颈过渡顺滑自然、无弯折畸变。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入为包含 2 个材质子件的 Compound Visual Shape（木柄 `320` 面加载木纹贴图 `512 × 512` + 钢铲 `492` 面 = `812` 面），世界系尺寸 `200.00 × 58.15 × 23.68 mm`（与 Blender 偏差 `0.000074 mm`）。
- **PressTilt 刚体全接触几何实测（沿 X 八等分，`z_min = 0`）**：
  - 体积质心 `com_x = 0.556`，稳居木柄底面支承区间 `[0.525, 0.986]` 内；
  - `+X` 木柄抓取区（`bins 4..7`）：宽 `12.5 mm`，`z_bot = 0.00 mm`、**顶高 `z_top = 5.66 mm`**（贴地细扁木柄无法直接竖夹）；
  - `−X` 宽刀片与刀颈悬空区：`bin 2`（刀片后沿，修复前曾低至 `3.13 mm`）已抬升至 **`z_bot = 8.67 mm`**；`bin 0`（外缘按压端）`z = 17.54..23.68 mm`，外侧 5% 刀尖底净空 **`press_tip5_zbot = 20.77 mm`**；
  - **真实刚体受限最大倾角**：考虑整片刀头与颈部全部顶点不干涉桌面，最大可倾角已从修复前的 `6.0°` 提升至 **`12.3°`**；按压下倾后木柄在 `0.85L` 处净抬 **`14.1 mm`**（总顶高 `19.8 mm`）、在 `0.95L` 处净抬 **`18.5 mm`**（总顶高 `24.2 mm`），完全满足与 `bimanual_pick_spoon`（`+12 mm`）同量级的安全抓握窗口，`BOG_PASS = True`。接入仿真须用多凸块分别描述贴地木柄与鹅颈翘起宽钢片。

## 署名说明

This work is based on "Ostehøvel" (https://sketchfab.com/3d-models/ostehvel-13b1bbea3be14431a3f872364a44a8dc) by Besart Ademi (https://sketchfab.com/besartademi8) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
