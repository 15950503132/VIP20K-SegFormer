$Host.UI.RawUI.WindowTitle = "Vessel V3.1"
Set-Location -LiteralPath $PSScriptRoot
while ($true) {
    Clear-Host
    Write-Host "血管分割训练  V3.1     关闭此窗口不影响训练" -ForegroundColor Cyan
    if (Test-Path progress.json) {
        $p = Get-Content progress.json -Raw | ConvertFrom-Json
        $n = $p.counts.'train/vip' + $p.counts.'train/atlas'
        Write-Host "最近更新 $($p.time)    阶段 $($p.phase)"
        if ($p.phase -eq "train") {
            Write-Host ("第 {0} 轮    {1}/{2} 张    {3:P1}" -f $p.epoch,$p.seen,$n,($p.seen/$n))
            if ($p.rate) {
                Write-Host ("平均损失 {0:F4}   每秒 {1:F1} 张   本轮训练预计还需 {2:F1} 分钟" -f $p.loss,$p.rate,(($n-$p.seen)/60/$p.rate))
            }
        }
        if ($p.best -ge 0) {Write-Host ("最佳验证均值 {0:F4}   连续未提升 {1}/8 轮" -f $p.best,$p.wait)}
        if (Test-Path history.json) {
            Write-Host "近期验证 Dice"
            Get-Content history.json -Raw | ConvertFrom-Json | ForEach-Object { $_ } | Select-Object -Last 5 | ForEach-Object {
                Write-Host ("第 {0} 轮   VIP静脉 {1:F4}    ATLAS静脉 {2:F4}    ATLAS动脉 {3:F4}" -f $_.epoch,$_.vip.vein.dice,$_.atlas.vein.dice,$_.atlas.artery.dice)
            }
        }
        if ($p.phase -eq "done") {Write-Host "训练与评估完成，详细结果见 results.json"; Read-Host "回车退出"; break}
        if (((Get-Date)-(Get-Item progress.json).LastWriteTime).TotalMinutes -gt 5) { Write-Warning "超过五分钟没有更新，请查看日志" }
    }
    if (Test-Path train.log) { Get-Content train.log -Tail 5 } else { Get-Content prepare.log -Tail 3 }
    Start-Sleep -Seconds 5
}
