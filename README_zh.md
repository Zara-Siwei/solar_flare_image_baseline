# 八位磁图图像的活动区标注与耀斑预报

Liu S.W. · 1.0

本目录配套论文的图像处理、磁核识别、NOAA 归属、时序建库、CEA 配准及预测模型。各入口脚本在 `methods` 内按顺序编号；FITS 转换脚本可独立使用。详细说明见 [README](README.md)，参数定义见 [Feature dictionary](feature_dictionary.md)。

## 直接运行演示

在本目录打开终端，安装 Python 3.12 及依赖：

```powershell
python -m pip install -r requirements.txt
python fits2jpg/hmi_to_jpg.py
python fits2jpg/mdi_to_jpg.py
python methods/01_build_archive.py --start 20240222 --end 20240225
python methods/02_cea_windows.py
python methods/03_extract_features.py
python methods/preview_archive.py
```

原始 FITS 双例用于校验 2010-05-01 的 MDI/HMI 标准化。活动区时序演示采用 2024-02-21 至 2024-02-26 的六张 HMI 日图，中间四天输出，两端作为时间上下文。结果写入 `output`；已生成的演示结果在 `examples/demo_result`。

如需将 MDI 幅值对齐到 HMI，可额外运行 `python fits2jpg/mdi_to_jpg_calib.py`。脚本使用 2010–2011 年 281 个重叠日拟合的分位映射曲线，在标准日面几何配准后，默认使用全局分位数映射、保留磁场符号，再裁剪量化为 JPEG。定标示例见 [20100501_mag_MDI_calib.jpg](examples/fits2jpg_preview/20100501_mag_MDI_calib.jpg)。原论文基线使用普通 MDI 转换，建库时每日选用一种 MDI 图像即可。

## 扩展至自己的图像与完整训练

把标准日图按观测源放入 `data/magnetograms/HMI` 和 `data/magnetograms/MDI`，或为建库脚本指定 `--images` 路径。参数都在配置文件和脚本顶部。修订后的 SRS、原表与耀斑列表在 `data/catalogs`。

建库完成后，`retrospective` 是研究用的回顾版，`issue_time` 是预报用的发报版。后者只利用当日和过去观测。CEA 时序窗用于展示完整轨迹，预测中的三帧 CEA 输入以发报日为中心。

完整历史数据的训练命令：

```powershell
python methods/04_train_mplus.py
python methods/05_train_severity.py
python methods/06_train_x_specialist.py
python methods/07_assemble_product.py
```

分档采用混合强场界面评分 R，两个边界为 0.6297 和 8.2556。G0 使用历史平滑发生率，G1 使用逻辑回归，G2 融合梯度提升树与 Transformer 图像专家。第04步输出历史最大 TSS 与名义 10% FPR 两个工作点；后面三个脚本分别训练多等级、X 级专项和整合回转信息。完整训练输入需用自己的长时段图像重建，随包仅附小型演示资料。
