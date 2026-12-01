# 在本机启动静态服务器，浏览器打开 http://localhost:8000
# （localhost 属于"安全上下文"，手机浏览器的运动传感器必须在这种环境下才可用）
param(
    [int]$Port = 8000
)

$py = "D:\anacona\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "服务目录: $PSScriptRoot"
Write-Host "本机打开: http://localhost:$Port/"
Write-Host ""
Write-Host "手机访问（同一 WiFi）需要 HTTPS 或把下面的地址加进 Chrome 白名单："
Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    ForEach-Object { Write-Host ("  http://{0}:{1}/" -f $_.IPAddress, $Port) }
Write-Host ""
Write-Host "Chrome 白名单（开发用）: chrome://flags/#unsafely-treat-insecure-origin-as-secure"
Write-Host "按 Ctrl+C 停止服务"
Write-Host ""

& $py -m http.server $Port --bind 0.0.0.0 --directory $PSScriptRoot
