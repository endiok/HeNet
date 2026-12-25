# RUGD 列表说明

由 `python tools/prepare_rugd.py` 生成。每行：`相对图像路径,相对标签路径`，相对项目根 **`datasets/`**。

- 图像：`datasets/RUGD/RUGD_frames-with-annotations/<seq>/<name>.png`
- 标签：`datasets/RUGD/RUGD_annotations/<seq>/<name>.png`（**RGB 彩色图**，不是灰度 ID）

划分沿用公开列表 `train_ours.txt` / `val_ours.txt` / `test_ours.txt`。  
原划分里 train 与 test 有 8 张重名，本目录的 `test.txt` 已去掉这些样本。

训练时 `rellis_group.py` 识别到 3 通道标签后，按 colormap 转 RUGD ID，再映射到 group6。
