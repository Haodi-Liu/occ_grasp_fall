# 精装书模型来源与当前处理结果

- 模型：Book Encyclopedia Set 01（仅提取单册 `book_encyclopedia_set_01_book05`，对应网格 `Cube.052`）
- 作者：John Malcolm
- 来源：[Poly Haven 模型页面](https://polyhaven.com/a/book_encyclopedia_set_01)
- 许可：**CC0 1.0 Universal（公有领域奉献）**，见同目录 `license.txt`
- 下载与处理日期：2026-11-20
- 下载格式：Poly Haven 2k glTF 2.0
- 原始文件（完整保留于 `raw/`）：`book_encyclopedia_set_01_2k.gltf`、`book_encyclopedia_set_01.bin`，以及 `raw/textures/` 下的 6 张原始 2k `.jpg` 贴图（cover/paper 的 diff/nor_gl/arm）。

## 当前资产

用于类 1（`EdgeHang`）与类 4（`WallLever`）扁平物体扩展的 **精装硬壳书（HardcoverBook）**：

- **抽取与重构方向**：从原始 20 本书套组中仅保留独立节点 `book_encyclopedia_set_01_book05`（网格名 `Cube.052`），保留世界位姿清除父级，重命名为 `Book_vis`。原始资产立放于书架（厚度在水平方向），已旋转平躺至工作台姿态：长边（书高）沿 X、宽度沿 Y、书厚沿 Z，绕 X 翻转调整使**正面封面朝 +Z**、封底平贴 **−Z**。
- **缩放与尺寸**：统一施加等比例缩放系数 **`0.82`**（原始单本 `19.15 × 163.06 × 237.42 mm`），最终 **X/Y/Z = 194.68 × 133.71 × 15.71 mm**（长宽比约 **1.46∶1**）。Metric，Unit Scale = 1，原点位于几何包围盒中心 `(0, 0, 0)`，Rotation = `(0, 0, 0)`，Scale = `(1, 1, 1)`。
- **拓扑核验**：含 **3,408 个顶点、3,362 个三角面**（零面积面 = 0，由封面 `1,104` 面 + 书芯纸页 `2,258` 面两套材质组成）；经重合顶点坐标焊缝检查，外部封面及书页轮廓完整无破洞，存在 94 条书壳内翻折边缝隙（原有材质分层结构）。
- **材质与导出**：将原始 cover/paper 的 diffuse 与 normal 贴图无损转为 `.png` 存放在 `textures/`（`book_cover_{baseColor,normal}.png`、`book_paper_{baseColor,normal}.png`），剔除外部 `arm` `.jpg` 依赖。已将贴图打包保存至 `book.blend`，并按 `Selected Only`、`UV`、`Normals`、`Materials`、`Triangulated Mesh`、`Scale = 1`、`Forward = Y`、`Up = Z`、`Path Mode = Relative` 导出 `book_visual.obj` 与 `book_visual.mtl`。

## 导出回读与 CoppeliaSim 4.1 导入核验

- **Blender 4.5.0 空场景回读**：维度一致（`194.682 × 133.712 × 15.706 mm`，尺寸偏差 `0.00094 mm`），3,362 个三角面完整，双向最近顶点最大偏差 **`0.835 μm`**；多视角 Cycles 渲染确认封面朝 +Z、书脊与纸页层纹理清晰完整。
- **CoppeliaSim 4.1 无头导入**：通过 `Shape.import_shape(..., scaling_factor=1.0, ignore_up_vector=False)` 成功导入为包含 2 个材质子件的 Compound Visual Shape（封面 `1,104` 面 + 纸页 `2,258` 面 = `3,362` 面），世界系尺寸 `194.68 × 133.71 × 15.71 mm`（与 Blender 偏差 `0.0001 mm`），两个材质子件的贴图均正常加载（纹理分辨率均为 `512 × 512`）。
- **直抓受阻核查**：平面长宽 `194.7 × 133.7 mm` 均远超 Panda 夹爪 `80 mm` 最大开口，闭合硬壳书平贴桌面 `H = 15.7 mm`、无提手与孔洞，平放时无法直接夹取；`WallLever` 接入时建议以**平直书页侧**朝向墙面推撬，避免圆弧书脊侧出现滑动。

## 来源链接与许可

Poly Haven "Book Encyclopedia Set 01" (https://polyhaven.com/a/book_encyclopedia_set_01) by John Malcolm, released under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/).
