# 砧板模型来源与当前处理结果

- 模型：Wooden cutting board；作者：[tamminen](https://sketchfab.com/tamminen)。
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/wooden-cutting-board-3cd5f83b88ec4a2a970cd97662ba1855)。
- 许可：CC BY 4.0，依据原包 `license.txt` 和 `scene.gltf`。
- 下载日期：未记录；本地处理日期：2026-10-14。原包文件时间不作为下载日期。
- 原始文件：`scene.gltf`、`scene.bin`、`license.txt`，以及 `textures/` 中的 `board_baseColor.png`、`board_metallicRoughness.png`、`board_normal.png`；均保留原样。

## 当前资产

用于 `bimanual_edge_board` 的**改造后近方形直角砧板**，由 Blender 4.5.0 处理：

- 尺寸：**150 × 135 × 13.718 mm**，长宽比约 1.11∶1；长轴 X、宽度 Y、厚度 Z。Metric，Unit Scale = 1；物体位于原点，Rotation = 0、Scale = 1，原点为几何包围盒中心。
- 原板对齐并居中后的尺寸约 `2.965786 × 2.000000 × 0.151525` 个导入单位，整体等比例缩放系数 `0.09053497942386832`。用矩形棱柱做 Exact Boolean Intersect，裁出无孔区域；最终居中后的范围为 `X ∈ [-75, 75] mm`、`Y ∈ [-67.5, 67.5] mm`，孔及孔口倒角均不保留。
- 四角为 **90° 直角**，圆角半径与板面外沿倒角均为 0；通过裁切改变平面轮廓，厚度保持 13.718 mm。没有单独压薄、增加支脚或隐藏支承。
- 原顶、底面 UV 和木纹保留，不拉伸贴图；新侧面使用原木纹贴图的侧边区域。按 OBJ 的 1 μm 坐标精度清理微小裁切碎面；66 个顶点、128 个三角面，单一闭合实体，无贯穿孔、开放边、非流形边或零面积三角面。
- `board.blend` 只有 `Board_vis` 一个 Mesh，三张 1024 × 1024 贴图已内嵌。`board_visual.obj` / `board_visual.mtl` 使用 Selected Only、UV、Normals、Materials、Triangulated Mesh、Scale = 1、Forward = Y、Up = Z；MTL 相对引用 `textures/`。OBJ 的普通材质保留木纹与法线贴图，不完整保留 glTF PBR。
- 已重新打开 `.blend`、在空场景回读 OBJ；尺寸与封闭性一致，顶点往返误差小于 0.1 μm。CoppeliaSim 4.1 导入后尺寸与三角面数一致，纹理已加载。原手机物理体约 221.66 × 103.77 × 12.77 mm，本板更短、更宽，厚度同量级。

本步完成资产转换；碰撞代理、关键点与悬挑抓取验收按任务接入步骤进行。

## 原包署名

This work is based on "Wooden cutting board" (https://sketchfab.com/3d-models/wooden-cutting-board-3cd5f83b88ec4a2a970cd97662ba1855) by tamminen (https://sketchfab.com/tamminen) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
