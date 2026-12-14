# 可选：将 ArenaDraftProbe 发布为单文件自包含版本（目标电脑无需安装 .NET 8 Runtime）
# 在主仓库根目录运行：powershell -ExecutionPolicy Bypass -File release\hs-arena-draft-ai\scripts\publish_self_contained_probe.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$ProbeProj = Join-Path $RepoRoot "csharp\ArenaDraftProbe\ArenaDraftProbe.csproj"
$OutDir = Join-Path $PSScriptRoot "..\probe\bin"

Write-Host "[Publish] Publishing self-contained win-x64 single-file ArenaDraftProbe.exe..."
dotnet publish $ProbeProj -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=true `
    -p:IncludeNativeLibrariesForSelfExtract=true `
    -p:DebugType=None `
    -p:DebugSymbols=false `
    -o $OutDir

Write-Host "[Done] Output written to: $OutDir"
