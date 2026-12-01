# 无线键盘模型来源与当前处理结果

- 模型：Apple Magic Keyboard
- 作者：cityon360（[Sketchfab 主页](https://sketchfab.com/cityon360)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/apple-magic-keyboard-6056fb3dfdc34a419cde55f61447add1)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt` 及 `raw/textures/` 下的 79 张原始 `.png` 贴图（机身底座 + 78 枚独立键帽）。

## 当前资产

用于类 1（`EdgeHang` 扁平物体推边悬挑）与类 4（`Pivot` 扁平物体靠墙撬起，通过 [class4_pivot_flat/magic_keyboard](../../class4_pivot_flat/magic_keyboard) 符号链接复用）的 **紧凑型无线键盘（MagicKeyboard）**：

- **合并、朝向与 BOG 尺寸调整**：合并所有网格组件并命名为 `MagicKeyboard_vis`，主轴长边沿 X、宽度沿 Y、厚度沿 Z。依据材质多边形分布（底壳最大单材质子集 vs. 78 枚键帽材质）自动确认**全部键帽朝 +Z、平滑铝合金底壳贴合 −Z**，同时将 X 向最宽键帽（空格键）旋至 **−Y 前沿**。原始模型尺度为 `4885.61 × 2000.00 × 180.15 mm`，经非等比真实尺度调整后为 **X/Y/Z = 245.00 × 106.00 × 11.50 mm**（符合紧凑型无线键盘厚度且宽度 `106 mm >> 80 mm` 夹爪开口）。Metric，Unit Scale = 1，原点居中于 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **3,922 个顶点、2,354 个三角面**（零面积面 = 0）；按重合顶点坐标焊缝检查，`welded_open_edges = 4`、`welded_non_manifold = 0`。
- **材质与导出**：将 79 张 `.png` 贴图归档于 `textures/` 并以相对路径重连，全部打包至 `magic_keyboard.blend`；导出 `magic_keyboard_visual.obj` 与 `magic_keyboard_visual.mtl`（`Forward = Y`、`Up = Z`、`Scale = 1`、`Triangulated`、`Path Mode = Relative`）。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`245.000 × 106.000 × 11.500 mm`，尺寸偏差 `0.0000 mm`），`2,354` 个三角面完整，双向最近顶点最大偏差 **`0.709 μm`**；多视角渲染确认键盘正面朝 `+Z`、光滑平底贴地朝 `−Z`。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入为 Compound Visual Shape（**79 个材质子件**、`2,354` 面完整，**`79 / 79` 张键帽/机身贴图全部正常加载**），世界系尺寸 `245.00 × 106.00 × 11.50 mm`（与 Blender 偏差 `0.000074 mm`）。
- **直抓受阻与机制适配核查**：平面长宽 `245.0 × 106.0 mm` 均远超 Panda 夹爪 `80 mm` 最大开口，`H = 11.5 mm` 平贴桌面且无外伸抓取把手，`BOG_PASS = True`。可平稳滑推悬挑（类 1）及作为扁平刚体推靠墙面撬起（类 4）。接入仿真时需构造贴合斜楔凸包/简单盒体作刚体碰撞代理。

## 署名说明

This work is based on "Apple Magic Keyboard" (https://sketchfab.com/3d-models/apple-magic-keyboard-6056fb3dfdc34a419cde55f61447add1) by cityon360 (https://sketchfab.com/cityon360) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
