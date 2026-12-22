# 血管与肿瘤分割成果归档

本分支基于 v3.1-ivc-validation。原始手术画面、带原图的对照视频、训练数据、数据索引、人工标注及图像缓存未入库。这里的预测掩膜仅供研究复核，不可直接视为人工标签。模型输出视频 prediction_only.mp4 使用纯色底，未嵌入源影像。

|位置|保存内容|
|---|---|
|v1、v2|VIP20K 权重、断点和训练记录|
|VesselV3|早期 pilot、joint、multi 试验的代码与权重|
|VesselV3/full|V3.1 最佳模型、训练断点、验证历史、测试结果、审计与监控脚本|
|VesselV3/full/ivc、nephrectomy|按帧预测统计、评估及肾部分切除术预测掩膜|
|VesselV3/full/vessel4|主动脉专项模型、训练结果、复核网页模板和转换脚本|
|VesselV3/full/tumor|独立肿瘤头、联合推理、SAM 提示跟踪、两例预测层、统计表和预览|

## 复现联合推理

在 Windows 的 CUDA 环境中，按 v31/requirements.txt 安装依赖并配置 FFmpeg。使用 Python 3.11、PyTorch 2.7.1。进入 VesselV3/full/tumor，运行以下命令，输入本人有权处理的本地视频。

    python predict.py "path/to/video.mp4"

该命令自动读取上级目录 best.pt 与当前目录 tumor_head.pt，不需要原训练集。蓝为静脉，红为动脉，黄为肿瘤候选。两个输出层可以重叠。运行结果写入带时间戳的目录。无参数演示依赖本地源帧与跟踪草稿。首次使用请勿直接执行训练脚本覆盖归档权重。last.pt 含优化器等状态，恢复训练需要原实验划分和缓存，仅加载可信来源的权重。

## 可选提示分割

在同一目录运行 python fetch_sam.py 获取并校验官方 SAM 2.1 Tiny 权重。按 [SAM 2 官方说明](https://github.com/facebookresearch/sam2) 安装依赖和 SAM 2，再运行 python prompt.py。第三方通用预训练模型和 Python 环境不属于本项目训练产物，未重复打包。复现原始数据实验需另行按来源条款准备视频和数据。重建复核网页请在 full 目录运行 v4cases.py。

## 结果解释

V3.1 的 VIP 测试静脉全局 Dice 为 0.7598，ATLAS 原三段测试视频动静脉 Dice 均为 0。主动脉试验最佳单视频验证 Dice 为 0.2252。肿瘤头使用 170 帧跟踪草稿及 50 帧假定阴性训练。另一例 660 帧仅 45 帧有候选区域。缺少人工真值，不能报告肿瘤 Dice。层文件与权重的 SHA-256 校验值见根目录 SHA256SUMS。
