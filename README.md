# 可微光栅化与网格优化实验

姓名：唐悦婷 学号：202311061051 专业：计算机科学与2技术（公费师范）

本项目演示了如何使用 PyTorch3D 实现可微光栅化，通过多视角二维图像优化三维网格形状。

## 实验目标

1. **理解并掌握可微光栅化的原理**，特别是在处理离散几何体（Mesh）边界时的数学近似方法。
2. **掌握如何通过多视角的二维图像**（剪影/RGB）反推并优化三维空间中的网格顶点坐标。
3. **深刻理解网格优化过程中正则化的作用**，对于防止拓扑崩坏和陷入局部最优的决定性作用。

## 实验原理

将一个初始的"球体"通过梯度下降，逐渐"捏"成一头"奶牛"的形状。这个过程需要解决两个问题：

### 1. 防梯度消失：软光栅化 (Soft Rasterization)

在传统渲染（硬光栅化）中，像素要么在三角形内，要么在三角形外。这种阶跃变化导致边界处的梯度为 0（即发生**梯度消失**），网络无法知道顶点该往哪个方向移动。

为了解决这个问题，我们需要使用**软光栅化**。它通过计算像素到三角形边缘的距离，并利用 Sigmoid 函数在边界处产生平滑的概率过渡：

$$A(d) = \text{sigmoid}\left(\frac{d}{\sigma}\right)$$

其中 $\sigma$ 控制边缘的模糊程度。这样，即使顶点在像素外部，也能提供微小但非零的梯度，引导顶点向正确方向移动。

### 2. 防局部最优：网格正则化 (Mesh Regularization)

如果仅依靠图像差异（Loss）去移动顶点，顶点会为了迎合某个视角的投影而疯狂交叉、重叠，最终变成一团充满尖刺的"刺猬"，彻底陷入**局部最优**。

为了保持网格的光滑和物理合理性，我们必须引入三种正则化损失：

- **拉普拉斯平滑 (Laplacian Smoothing)**：约束相邻顶点，防止表面出现尖锐突起。
- **边长一致性 (Edge Length Penalty)**：惩罚过长或过短的边，防止三角形严重拉伸。
- **法线一致性 (Normal Consistency)**：约束相邻三角形面的法线方向接近，保持表面平滑。

最终的总 Loss 为：

$$L_{total} = L_{silhouette} + w_{lap}L_{lap} + w_{edge}L_{edge} + w_{normal}L_{normal}$$

## 项目结构

```
diff-rendering/
├── data/
│   └── cow_mesh/           # 目标奶牛模型
│       ├── cow.obj
│       ├── cow.mtl
│       └── cow_texture.png
├── fit_textured_mesh.ipynb # 原始 Jupyter Notebook 教程
├── run_fit_textured_mesh.py    # 完整版优化脚本 (2000次迭代)
├── run_fit_textured_mesh_fast.py # 快速版优化脚本 (500次迭代)
├── generate_animation.py   # 生成 GIF 动画
├── plot_image_grid.py      # 可视化工具函数
├── final_model.obj         # 优化后的网格模型
└── *.gif / *.png           # 可视化结果
```

## 环境配置

由于涉及底层 CUDA/C++ 算子，需安装以下依赖：

```bash
# 使用 Conda 安装 (Windows 用户推荐)
conda install pytorch torchvision pytorch3d -c pytorch -c nvidia -c pytorch3d

# 或使用 pip
pip install torch torchvision pytorch3d
```

> **注**：Windows 用户建议通过 Conda 安装，macOS 用户由于 Apple Silicon 的支持，可直接编译或使用兼容版本。

## 实验步骤

### 1. 加载目标模型并生成参考图

载入目标奶牛网格（Target Mesh），在空间中均匀设置多个摄像机视角，渲染出奶牛的目标剪影图（Silhouettes）。

### 2. 初始化源模型与渲染管线

- 初始化一个细分等级较高的**球体网格（Source Mesh）**
- 构建基于 PyTorch3D 的**软剪影光栅化器（SoftSilhouetteShader）**

### 3. 执行可微优化循环

1. 将球体的顶点偏移量 `deform_verts` 设为可微参数 `requires_grad=True`
2. 在循环中，计算当前形变后球体的剪影图，与目标剪影图计算 MSE Loss
3. **重点**：在 Loss 中加入拉普拉斯、边长和法线正则化惩罚
4. 使用 Adam 或 SGD 优化器更新顶点偏移量

### 4. 可视化与输出

实时或定期展示球体逐渐变为奶牛的中间过程。

## 运行方法

```bash
# 快速版 (500次迭代，约5-10分钟)
python run_fit_textured_mesh_fast.py

# 完整版 (2000次迭代，效果更好)
python run_fit_textured_mesh.py

# 生成动画
python generate_animation.py
```

## 参考效果

| 初始球体 | 优化过程 | 最终结果 |
|:--------:|:--------:|:--------:|
| ![](silhouette_iter_0.png) | ![](silhouette_iter_500.png) | ![](silhouette_final.png) |

![](cow_rotation.gif)

## 参考资料

- [PyTorch3D 官方文档](https://pytorch3d.org/)
- [Fit Textured Mesh Tutorial](https://github.com/facebookresearch/pytorch3d/tree/main/docs/tutorials)

## License

This project is based on PyTorch3D tutorials from Meta Platforms, Inc.
