# 正八边形斜壁实木托盘模型来源与当前处理结果

- 模型：Wooden_Tray
- 作者：National Heritage Administration（[Sketchfab 主页](https://sketchfab.com/NHA_Asset)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/wooden-tray-5f00c9981f6a4de99f91b0a34bf88fcb)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt` 及 `raw/textures/` 下的原始 PNG 贴图（`M_Wooden_Tray_baseColor.png`、`M_Wooden_Tray_metallicRoughness.png`、`M_Wooden_Tray_normal.png`，均 `512 × 512`）。

## 当前资产

用于类 2（`PressTilt` 可利用边缘的大面积物体）替换 `carved_wood_dish` 的 **正八边形斜壁木托盘（Octagonal Wooden Tray）**：

- **八边形对齐、压浅与侧壁缓坡改造（BOG 关键处理）**：提取单网格 `WoodenTray_vis`，凹面向 **+Z**、平底朝 **−Z**。沿 Z 轴旋正八边形直边与 `±X`、`±Y` 对称平行；原始尺幅为 `675.29 × 675.29 × 129.85 mm`（原始侧壁与桌面夹角约 **`57.9°`**，直壁过高易导致夹爪直接抓起）。为此先定标平面跨度至 **`185.00 × 185.00 mm`** 并将总高压缩至 **`14.50 mm`**（`≤ 20 mm` 防顶部直捏），再将下盘底及内底面区域（`z < z_min + 0.35H`）整体径向内收 **`0.78×`**，使底足半径 `r_bot = 61.04 mm`、外沿 `r_top = 102.00 mm`，**最终侧壁与桌面倾角从 `57.9°` 平顺降至 `19.5°`**（缓坡宽斜沿，既直观贴近现实浅盘，又杜绝夹爪卡抓侧壁）。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **130 个顶点、80 个三角面**（零面积面 = 0，`welded_open_edges = 0`, `welded_non_manifold = 0`）。
- **材质与导出**：整理 `textures/wooden_tray_baseColor.png` 与 `textures/wooden_tray_normal.png`，新建 Clean PBR 材质 `WoodenTray_wood`（Roughness = `0.58`, Metallic = `0.0`，不接入 `metallicRoughness`/自发光以免 CoppeliaSim 发白）打包保存至 `wooden_tray.blend`；导出 `wooden_tray_visual.obj` 与 `wooden_tray_visual.mtl`（`Forward = Y`、`Up = Z`、`Scale = 1`、`Path Mode = Relative`）。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`185.000 × 185.000 × 14.500 mm`，尺寸偏差 `0.00012 mm`），`80` 个三角面完整，双向最近顶点最大偏差 **`0.740 μm`**；多视角渲染确认胡桃木纹理与缓坡斜壁完整。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `185.00 × 185.00 × 14.50 mm`（与 Blender 偏差 `0.000070 mm`）、`80` 面、木纹贴图加载正常（纹理句柄 `512 × 512`）。
- **PressTilt 自审几何实测**：
  - 底部支承比例 `sup_xy = (0.599, 0.599)`，外框 `185.0 × 185.0 mm >> 80 mm`；
  - 外侧 8% 八边形盘沿初始底净空 **`9.09 mm`**（远小于 Panda 单指 `20 mm` 厚度），总高 `14.50 mm`、`19.5°` 缓倾外斜壁彻底阻断直抓；
  - 按压任意一侧外缘使其触桌倾转 **`13.8°`** 时，对侧盘沿底部净空可升至 **`45.3 mm`**（充足容纳下方手指），`BOG_PASS = True`。接入仿真时建议由八角底盘 + 外圈八边形斜壁凸块搭建 `WoodenTray_phy`。

## 署名说明

This work is based on "Wooden_Tray" (https://sketchfab.com/3d-models/wooden-tray-5f00c9981f6a4de99f91b0a34bf88fcb) by National Heritage Administration (https://sketchfab.com/NHA_Asset) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
