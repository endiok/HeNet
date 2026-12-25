# 列表说明

每行：`相对图像路径,相对标签路径`，相对项目根 **`datasets/`**（配置里 `im_root=../../datasets`）。

标签文件在：

`datasets/Rellis_3D_pylon_camera_node_label_id/.../*.png`

训练时由 `henet/data/navigability.py` 在线映射到 **group6**
（0–5：background / L1 / L2 / L3 / forbidden / obstacle）。
未映射细类 → ignore=255。

RUGD 与混合列表见 `datasets/rugd/`、`datasets/rellis_rugd/`，由 `python tools/prepare_rugd.py` 生成。
