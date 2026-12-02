# 水下全身跟踪参考轨迹

有自己的传感器观测和参考轨迹时，仅加载权重即可推理。要复现我们的 Stonefish 评估或继续训练，使用配套的 `rovmimic_refs_v1.tar.zst` 即可。这个包只有训练和测试参考轨迹及数据说明。原始视频可按需从 USIM 项目获取。

## 来源与划分

USIM 是 U0 使用的水下仿真数据集，包含 1,750 条训练示范和 525 条测试示范。我们保留原划分，在 Stonefish 中重放低维控制指令，对原始机械臂运动和随机动臂两种设置生成轨迹，剔除异常片段。每条参考记录均为 50 Hz。原始 USIM 数据卡标注 Apache-2.0，包内保留原始来源、作者文献和该许可证正文。[USIM 数据卡](https://huggingface.co/datasets/Vincent2025hello/usim) · [Gu 等，USIM and U0](https://arxiv.org/abs/2510.07869)

| 目录 | 参考片段 | 帧数 | 时长 | 用途 |
|---|---:|---:|---:|---|
| `data/refs/usim_train_v1/` | 3,469 | 6,933,190 | 38.52 小时 | 热启动或从头训练 |
| `data/refs/usim_test_v1/` | 1,037 | 2,063,305 | 11.46 小时 | 闭环评估 |

## 解压和使用

将轨迹包放入仓库根目录的 `data/downloads/`，按用途执行下列命令。完整数据解压后约 1.7 GiB，需要系统可调用 `zstd`。

```bash
# 在仓库根目录解压两份划分
tar -I zstd -xf data/downloads/rovmimic_refs_v1.tar.zst

# 只做评估时，也可仅提取测试集
# tar -I zstd -xf data/downloads/rovmimic_refs_v1.tar.zst data/refs/usim_test_v1
```

每个目录下，数组以帧为第一维。训练和评估命令见[权重使用说明](USAGE.md)。

| 文件 | 内容 |
|---|---|
| `root_pos_w.npy`、`root_quat_w.npy`、`root_lin_vel_w.npy`、`root_ang_vel_w.npy` | 航行器位姿及线、角速度。世界坐标使用 NED，四元数顺序为 wxyz |
| `joint_pos.npy`、`joint_vel.npy`、`joint_names.json` | 七个仿真关节的位置、速度和列顺序 |
| `ee_pos_w.npy`、`ee_quat_w.npy` | 两指之间工具中心点（TCP）在世界系中的位姿 |
| `actions.npy` | 用于生成参考的 15 维仿真指令，含 8 个推进器和 7 个舵机目标 |
| `motion_ends.npy`、`motion_names.json`、`meta.json` | 各段的累计结束下标（不含）、片段名称、源 episode、动臂方式和跳过原因 |

## 从 USIM 重新生成

已解压的参考轨迹可直接使用。需要从原始数据重建时，在完成仓库安装、准备好自己获准使用的 Alpha5 网格后，于仓库根目录运行以下命令。脚本会下载 USIM 的元数据与 parquet，已有完整划分时跳过该划分。

```bash
conda activate rovmimic
bash scripts/prepare_data.sh
```

对外分享时分发 `rovmimic_refs_v1.tar.zst`。运行 Stonefish 所需的 Alpha5 模型由接收方凭自己的 Reach Robotics 授权准备。组内旧包 `rovmimic_data_v1.tar.zst` 含受限网格，仅供组内使用。
