# RASC-Fuse 方法与实验说明稿

RASC-Fuse (Reliability-Adaptive Structure and Contrast Fusion) 是在原始 C2RF 上实现的双模态融合实验框架。RoadScene 与 OSDataset 共用入口和评估协议，分别使用配置与检查点。两组数据的模块启用情况不同，不能表述为一组权重跨域泛化。

## 简明流程图

~~~mermaid
flowchart LR
 A[可见光/光学] --> B[输入校准]
 C[红外/SAR] --> B
 B --> D[C2RF 编码器]
 D --> E[可靠特征与互补融合]
 E --> F[重建器]
 F --> G[输出校准]
 G --> H[融合图]
~~~

## 四项核心改进

1. RMSC：OS 光学图像进行轻量对比度校准，SAR 张量进行局部散斑收缩；位于编码器之前。RoadScene 不启用。
2. RDFE：可靠细节与频率专家模块；位于融合特征提取阶段，RoadScene 启用。
3. CIG：互补交互门控；位于双模态特征交互阶段，RoadScene 启用。
4. RFL：结构、梯度、对比度与细节约束组合的融合损失；位于训练目标，两个数据集启用，但使用各自权重。

DLC（OS 亮度域输出校准）与 DDC（Road 细节及源图一致性校准）属于额外输出策略，在定量实验中须独立消融。模块名称本身不代表方法首创；论文新颖性还需与相关研究逐项核对。

## 对比和消融

完整 12 指标及验证、测试集各自的 baseline/改进模型结果在 figures/validation_baseline_vs_rasc.csv。指标为 EN、SD、SF、MI、AG、CC、SCD、SSIM、VIF、Qabf、MSE、PSNR，MSE 越低越好。MSE 和 PSNR 是双源参考指标，并非有真值重建误差。现有测试集参与过模型选择，最终论文应在冻结方案后使用独立保留集再报告。

RoadScene 消融：baseline、RFL、RDFE+RFL、RDFE+CIG+RFL、去 RDFE、去 CIG、去 RFL、去 DDC、完整模型。OSDataset 消融：baseline、RFL、去 RFL、去 RMSC、去 DLC、完整模型。所有训练型消融应固定随机种子、训练轮数、样本划分及评价代码。

## 图像说明

figures/roadscene_qualitative.png 和 figures/osdataset_qualitative.png 各包含 4 组固定样本。候选图另列于 figures/candidates/，红框标记同一位置，局部放大与原图、baseline、改进结果同时展示。红框仅辅助观察，不替代整体指标与人工盲评。

## 可直接修改的论文描述

针对可见光/红外和光学/SAR 的统计差异，本文在统一融合框架内设计按数据域启用的输入校准、可靠特征提取、互补交互和结构细节联合损失。OS 光学/SAR 输入经专门校准后送入编码器，RoadScene 在融合层引入可靠细节与互补交互。训练目标同时约束结构保真、梯度、对比度与细节；输出端按数据域进行轻量校准。实验通过同一双源参考评价协议报告 12 项指标，并以固定样本的源图、基线图与改进图进行定性比较。各模块的独立作用由同预算消融验证。

## 主结果与消融的判定口径

主结果采用已选定的 RASC-Fuse 检查点，与原始 C2RF 检查点比较；RoadScene val/test 和 OSDataset val/test 均为 12/12 指标提升，逐项数值见 figures/validation_baseline_vs_rasc.csv。消融采用新的同预算训练，旨在估计模块作用，允许单项指标取舍；RoadScene 完整模型 12/12，OSDataset 完整模型 10/12。两类实验使用不同检查点，不能混用数值或声称消融完整模型就是主结果检查点。此前模型选择使用过测试集，正式论文应在冻结方案后增加独立保留集。
