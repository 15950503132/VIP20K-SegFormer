import json,time,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def read(name):return json.loads(Path(name+'.json').read_text(encoding='utf8'))
def report():
    p=read('progress')
    h=read('history')
    lines=['# V3.1 血管分割训练记录','',f"最近记录 {p['time']}，状态 {p['phase']}。训练 29,837 帧，验证 3,291 帧。",'','## 验证集全局 Dice','','|轮次|训练损失|VIP 静脉|ATLAS 静脉|ATLAS 动脉|三项均值|','|---:|---:|---:|---:|---:|---:|']
    for a in h:
        lines.append(f"|{a['epoch']}|{a['train_loss']:.4f}|{a['vip']['vein']['dice']:.4f}|{a['atlas']['vein']['dice']:.4f}|{a['atlas']['artery']['dice']:.4f}|{a['selection']:.4f}|")
    if p['phase']=='done':
        r=read('results')
        lines+=['',f"## 第 {r['best_epoch']} 轮最佳权重评估",'','|数据集|类别|阳性帧数|Dice|精确率|召回率|','|---|---|---:|---:|---:|---:|']
        for key,title in [('test/vip','VIP 测试'),('test/atlas','ATLAS 测试'),('kidney_holdout/atlas','留出视频全片'),('kidney85','肾脏同屏子集')]:
            for k,s in r[key].items():
                name='静脉' if k=='vein' else '动脉'
                lines.append(f"|{title}|{name}|{s['positive']}|{s['dice']:.4f}|{s['precision']:.4f}|{s['recall']:.4f}|")
    lines+=['','ATLAS 验证仅含一段视频。肾脏同屏子集来自留出视频，血管标注未细分为肾动脉和肾静脉。']
    Path('report.tmp').write_text('\n'.join(lines),encoding='utf8')
    os.replace('report.tmp','report.md')
    return p['phase']=='done'
while True:
    try:
        if report():break
    except (OSError,ValueError):pass
    if time.time()-Path('progress.json').stat().st_mtime>1200:raise SystemExit('training status stalled')
    time.sleep(30)
from preview import preview
preview()
