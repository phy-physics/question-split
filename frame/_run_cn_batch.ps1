# 中文卷全量重跑(最终码): 逐张 add_frame2.py, 日志汇总到 output\_batch_cn2.log
$py = "D:\Software\pytorch\Anaconda3\python.exe"
Set-Location "c:\Users\PHY\文档\Trae-CN\default"
"START $(Get-Date -Format 'HH:mm:ss')" | Out-File output\_batch_cn2.log -Encoding utf8
foreach ($f in (Get-ChildItem "images\IMG_*.jpg" | Sort-Object Name)) {
  "=== $($f.Name) ===" | Add-Content output\_batch_cn2.log -Encoding utf8
  & $py add_frame2.py $f.FullName *>> output\_batch_cn2.log
  "=== $($f.Name) exit=$LASTEXITCODE ===" | Add-Content output\_batch_cn2.log -Encoding utf8
}
"BATCH_CN_DONE $(Get-Date -Format 'HH:mm:ss')" | Add-Content output\_batch_cn2.log -Encoding utf8
