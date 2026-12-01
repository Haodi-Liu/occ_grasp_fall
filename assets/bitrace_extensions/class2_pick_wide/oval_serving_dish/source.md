# 彩绘波浪边长椭圆瓷盘模型来源与当前处理结果

- 模型：Serving Dish With Butterflies And Beetles
- 作者：The Hunt Museum（[Sketchfab 主页](https://sketchfab.com/TheHuntMuseum)）
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/serving-dish-with-butterflies-and-beetles-2c88768795734d199b1573485c23027e)
- 许可：**CC-BY-4.0**（[协议文本](http://creativecommons.org/licenses/by/4.0/)），见同目录 `license.txt`
- 下载与处理日期：2026-11-21
- 下载格式：Sketchfab glTF 2.0
- 原始文件（完整保留于 `raw/`）：`scene.gltf`、`scene.bin`、`license.txt` 及 `raw/textures/initialShadingGroup_baseColor.png`（`2048 × 2048`）。

## 当前资产

用于类 2（`PressTilt` 可利用边缘的大面积物体）的 **长椭圆蝴蝶甲虫彩绘浅瓷盘（Oval Serving Dish）**：

- **合并调平、尺度重设、焊接与减面**：原始 glTF 拆分为 `Object_0 .. Object_6` 共 7 块未焊接三角片汤（`450,456` 顶点、`150,152` 三角面），以毫米作米单位导入（`396.81 × 289.33 × 51.28 m`）且自带约 `0.57°` 扫描倾角。处理中先合并全部子件为 `OvalServingDish_vis`，通过 3D PCA 将长轴对齐 X、短轴对齐 Y、盘面法向旋正至 **+Z** 消除倾斜并核定凹面朝 **+Z**；标定尺度为 **`225.00 × 163.98 × 16.50 mm`**（长宽比约 `1.37 : 1`，`H = 16.50 mm ≤ 20 mm`）；再经 `0.03 mm` 顶点焊接（`450,456 → 74,949` 顶点）结合保 UV 折叠减面（`COLLAPSE`, `ratio = 0.06`）将三角面精简至 **`8,997` 面**，完好保留波浪盘沿、椭圆底足圈及蝴蝶/甲虫彩绘纹理。Metric，Unit Scale = 1，原点居中 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **4,471 个顶点、8,997 个三角面**（零面积面 = 0；焊接后保留原始博物馆实扫描自带的 `welded_open_edges = 296`、`welded_non_manifold = 164` 微小扫描裂隙特征，视觉与外轮廓无撕裂）。
- **材质与导出**：整理 `textures/oval_serving_dish_baseColor.png`，新建洁净白瓷材质 `OvalServingDish_porcelain`（Roughness = `0.28`, Metallic = `0.0`）打包保存至 `oval_serving_dish.blend`；导出 `oval_serving_dish_visual.obj` 与 `oval_serving_dish_visual.mtl`（`Forward = Y`、`Up = Z`、`Scale = 1`、`Path Mode = Relative`）。
- **预览图**：参见同目录 [preview.png](./preview.png)。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`225.000 × 163.978 × 16.500 mm`，尺寸偏差 `0.00061 mm`），`8,997` 个三角面完整，双向最近顶点最大偏差 **`0.847 μm`**；多视角渲染确认盘内彩绘无破图、底部椭圆底足圈清晰平贴 `z = 0`。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入，世界系尺寸 `225.00 × 163.98 × 16.50 mm`（与 Blender 偏差 `0.000062 mm`）、`8,997` 面、彩绘纹理加载正常（纹理句柄 `512 × 512`）。
- **PressTilt 自审几何实测**：
  - 底部椭圆足圈支承比例 `sup_xy = (0.754, 0.631)`，外径 `225.0 × 164.0 mm >> 80 mm`；
  - 外侧 8% 盘沿初始底净空：X 向 `6.72 / 7.76 mm`、Y 向 `8.73 mm`（均远小于 Panda 单指 `20 mm` 厚度），总高 `16.50 mm` 极浅光滑斜沿无法直抓；
  - 按压长轴或短轴外缘使倾角达 **`15.6°`** 时，对侧盘沿底部净空可抬高 **`47.7–61.7 mm`**（清晰容指抓握），`BOG_PASS = True`。接入仿真时建议使用“椭圆平底盘体 + 分段椭圆外斜壁凸块”组建碰撞代理 `OvalServingDish_phy`。

## 署名说明

This work is based on "Serving Dish With Butterflies And Beetles" (https://sketchfab.com/3d-models/serving-dish-with-butterflies-and-beetles-2c88768795734d199b1573485c23027e) by The Hunt Museum (https://sketchfab.com/TheHuntMuseum) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
