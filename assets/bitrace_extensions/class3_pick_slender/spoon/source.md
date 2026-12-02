# 勺子模型来源与处理记录

- 模型名称：SPOON
- 作者：[showmedia](https://sketchfab.com/showmedia)
- 来源：[Sketchfab 模型页面](https://sketchfab.com/3d-models/spoon-40d1e9d807fc41fc9b94c5511742071a)
- 许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，依据下载文件中的 `license.txt` 和 `scene.gltf` 元数据。
- 下载日期：未记录，待确认。包内文件的修改时间不能作为本次下载日期。
- 本地核对日期：2026-10-13
- 下载格式：glTF 2.0，使用外置二进制文件。
- 原始压缩包：当前目录未发现，原包文件名未知。

## 当前原始文件

| 文件 | 用途 |
|---|---|
| `scene.gltf` | 模型结构、材质、变换及二进制数据引用 |
| `scene.bin` | 顶点、法线、UV 和三角面索引数据，必须与 glTF 一起保留 |
| `license.txt` | 来源、作者和许可说明 |

本模型没有引用图片纹理，不需要 `textures/` 目录。`scene.bin` 实际大小为 1,735,712 字节，与 glTF 声明一致。

## 处理记录

2026-10-13：完成文件引用检查，并在 Blender 4.5.0 后台成功导入。导入得到一个勺子 Mesh，含 61,440 个三角面。此次仅在内存中验证导入，未保存 Blender 文件或导出网格，原始文件未修改。

2026-10-14：完成指南第 2 步。使用 Blender 4.5.0 导入，保留世界位姿解除父级，删除 Empty，设置 Metric、Unit Scale = 1。导入后的长轴已沿 X、宽度沿 Y、勺头凹面朝 +Z，无需额外翻转；勺头位于 −X 端，勺柄朝 +X。

- 应用 Rotation & Scale 后，原长轴尺寸为 4.278453826904297 Blender 单位；整体等比例缩放系数为 `0.046745859156486755`，然后应用 Scale。
- 最终 X/Y/Z 尺寸约为 `0.200000003 × 0.045189861 × 0.014993150 m`，即 `200 × 45.19 × 14.99 mm`。Z 是整体高度包络，不是壁厚或离桌净空。
- 原点设置为几何包围盒中心，物体放在世界原点；Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。此原点不代表物理质心。
- 保留原始 61,440 个三角面、灰色材质和法线；未合并顶点、减面、细分、压薄、填平勺头或添加几何。正面、侧面和底面检查通过；按重合位置核对接缝后，无开放边、非流形边、绕序不一致或零面积三角面。
- 保存 `spoon.blend`，场景中只有一个无父级的勺子 Mesh。导出 `spoon_visual.obj` 和 `spoon_visual.mtl`，使用 Selected Only、Normals、Materials、Triangulated Mesh、Scale = 1、Forward = Y、Up = Z。
- 在空场景用相同轴约定重新导入 OBJ，尺寸、朝向及网格完整性检查通过；双向最大顶点偏差约 `0.00084 mm`，来自 OBJ 文本导出精度。另已重新打开保存的 `.blend` 检查单位、尺寸和变换。

原始 `scene.gltf`、`scene.bin` 和 `license.txt` 未修改。本次仅完成第 2 步，尚未进行仿真接触验收。

## 原包署名文本

This work is based on "SPOON" (https://sketchfab.com/3d-models/spoon-40d1e9d807fc41fc9b94c5511742071a) by showmedia (https://sketchfab.com/showmedia) licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/).
