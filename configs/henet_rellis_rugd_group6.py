## RELLIS + RUGD 混合训练：group6（用户偏好的六分组）
## 须先运行: python tools/prepare_rugd.py
## 旧权重与当前 GA / 多尺度结构不通用，需要重训

cfg = dict(
    model_type='henet',
    label_mode='group6',
    n_cats=6,
    num_aux_heads=4,
    attn_size=(32, 32),
    attn_canon_size=(64, 64),
    ga_loss_weight=0.5,
    bd_loss_coeff=10.0,
    lr_start=5e-3,
    weight_decay=1e-4,
    warmup_iters=400,
    # 混合集约 8512 张，batch=2 → 8000 iter ≈ 1.9 epoch
    max_iter=100000,
    dataset='RellisGroupDataset',
    im_root='../../datasets',
    train_im_anns='./datasets/rellis_rugd/train.txt',
    val_im_anns='./datasets/rellis_rugd/val.txt',
    scales=[0.25, 2.0],
    cropsize=[512, 512],
    cropsizes=[[384, 384], [512, 512], [640, 640]],
    eval_check_sizes=[[512, 512], [768, 768], [1024, 1024]],
    bn_var_max=1e6,
    img_mean=[0.3257, 0.3690, 0.3223],
    img_std=[0.2112, 0.2148, 0.2115],
    ims_per_gpu=2,
    use_fp16=True,
    load_backbone_pretrain=True,
    respth='./res/henet_rellis_rugd_group6_10000_resrobust',
)
