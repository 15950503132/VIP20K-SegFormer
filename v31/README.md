# V3.1 腹腔镜血管分割

沿用 V2 的 SegFormer 主干，输出背景、静脉和动脉。仅供研究。模型输出通用静脉掩膜，无法单独命名下腔静脉或肾静脉。

## 运行环境

Windows、Python 3.11、支持 CUDA 的 PyTorch 2.7.1 和 FFmpeg（含 libx264）。在独立环境中运行，先安装适合本机 CUDA 的 PyTorch，再安装本目录 requirements.txt。以下命令从 v31 目录运行。路径变量请使用绝对路径。

| 环境变量 | 内容 |
| --- | --- |
| V2_ROOT | V2 的 best.pt 和 split.json 所在目录 |
| VIP_ROOT | 包含 VIP20K 子目录的解压根目录 |
| ATLAS_ROOT | 已按 ATLAS 官方脚本配对 images 与 masks 的目录，下一层为 train、val、test |
| V31_WEIGHTS | 仅用于腔静脉对比，默认读取当前目录 best.pt |
| IVC_VIDEO_DIR | 外部视频所在目录，默认为 v31/ivc |

## 复现训练

运行 python prepare.py 生成 640×384 图像和标签缓存，预留至少 50 GB。固定 12 段 ATLAS 视频和 V2 病例划分，合计 47,756 帧。未使用后续新增视频。缓存完成后运行 python train.py。存在 last.pt 时会恢复进度，请只加载自己信任的断点。重新开始实验请使用独立目录。

每轮全量遍历，批量 8，最多 50 轮。VIP20K 只监督静脉和非静脉，ATLAS 将 2、11、15、37 合并到静脉，3、10 合并到动脉。验证集三项全局 Dice 均值用于选权重，连续 8 轮未改善停止。肾脏同屏评估沿用原实验的 32 与 2、3、10、11 共现规则。

可依次运行 counts.py、alignment.py、review.py、byvideo.py 和 strategy.py 检查分布、标注和采样。vip_cases.py 比较 V2 与 V3.1 的两例 VIP 测试结果。preview.py 输出验证集对照图。

## 下腔静脉对比

运行 python ivc_test.py 处理 ATLAS 视频 SbqubK1FX50、TJNzaGq4l1I、X2n2mJxEwKs。只需模型权重和这三段的配对帧。输出目录 ivc 包含每帧计数、预览图和按 15 帧每秒拼接的阳性帧片段。控制台依次输出有重叠的帧数、全局 Dice、像素召回率。只评估标签 11 阳性帧，其他静脉预测也计入预测面积，不能据此推断全片误报率。首段参加过 V3.1 训练。另两段的腔静脉标签未区分上、下腔静脉。

运行 python fetch_external.py 获取 [PMC10389522](https://pmc.ncbi.nlm.nih.gov/articles/PMC10389522/) 和 [PMC12490690](https://pmc.ncbi.nlm.nih.gov/articles/PMC12490690/) 的公开配套视频，遵守各来源使用条件。也可以自行提供 ext10389522.mp4 和 ext12490690.mp4。运行 python ext_test.py 对比 203–241 秒和 346–368 秒两个片段。CSV 为预测面积比例。没有像素级真值，无法计算 Dice。

仓库只提供代码和说明。数据、视频、权重及生成结果请保留在本地。
