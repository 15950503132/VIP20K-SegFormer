# VIP20K SegFormer

腹腔镜胰腺手术静脉二分类分割。基于 PyTorch 自定义轻量 SegFormer，预测可见目标静脉区域，不区分具体静脉。仅供科研。

## 本机实验

| 模型 | 输入 | 全局 Dice | 逐帧平均 Dice | 小面积组平均 Dice |
| --- | --- | ---: | ---: | ---: |
| V1 从零训练 | 320×192 | 0.7328 | 0.6613 | 0.2365 |
| V2 从 V1 微调 | 640×384 | 0.7715 | 0.6930 | 0.2889 |

按病例划分，训练 18 例，验证 3 例，测试 2 例（两个术式各自的 Case 01，共 1946 帧）。评估统一采用 320×192 网格，小面积组指专家标注占比低于 1% 的 132 帧。此划分与论文不同。两例测试结果不足以说明跨中心泛化能力。

## Windows 复现

使用 Python 3.10、支持 CUDA 的 PyTorch 1.13.1（本机 cu116）和 NVIDIA GPU。先安装对应的 CUDA 版 PyTorch，再安装其余依赖。图表使用 Windows 微软雅黑字体。V2 断点锁依赖 msvcrt。

从 [Kaggle](https://www.kaggle.com/datasets/prohuge/vip20k) 获取数据。将 VIP20K_ROOT 设为解压后的绝对路径，其下应有 VIP20K/VIP20K/LDP-PUMCH 和 VIP20K/VIP20K/LPD-PUMCH。在仓库根目录执行以下 PowerShell 命令。

~~~powershell
python -m pip install -r requirements.txt
$env:VIP20K_ROOT = 'D:\datasets\archive'
python prepare.py
python v1/train.py
python v1/evaluate.py
python v1/report.py
python v2/train.py --check
python v2/train.py
python compare.py
~~~

prepare.py 仅按文件名匹配图像和掩膜，要求与本次实验相同的 18872 对文件。V1 包含试训和 10 轮正式训练。V2 读取 v1/best.pt，最多 20 轮，连续 4 轮验证全局 Dice 未提高时早停。再次运行训练会读取相应目录中的 last.pt，仅使用可信权重。compare.py 生成原图、专家标注、V1、V2 四列对比，沿用本次选定的十帧。数据、医学影像、模型权重和生成物均未包含。

[VIP20K 原始论文](https://doi.org/10.3389/fsurg.2026.1711392)

## V3.1 联合分割和下腔静脉验证

见 [V3.1 的环境、训练及验证步骤](v31/README.md)。该版本使用单独的 PyTorch 2 环境。

## V4.1 本地训练成果

- [完整成果清单与使用方法](ARTIFACTS.md)
- [肿瘤与血管联合推理](VesselV3/full/tumor/) 和 [肿瘤分割头](VesselV3/full/tumor/tumor_head.pt)
- [V3.1 训练报告](VesselV3/full/report.md) 与 [数据审计](VesselV3/full/audit17.md)

肿瘤分支使用单病例伪标注进行探索性试训，跨病例表现很弱。输出未经医学核实，不能用于诊断或确定切缘。
