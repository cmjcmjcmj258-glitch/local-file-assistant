[CmdletBinding()]
param([string]$Python = '')

$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'Build this distribution from Windows.'
}
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (!$Python) {
    $Python = Join-Path $projectRoot '.venv-build\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $Python -PathType Leaf)) {
        $Python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    }
}

function Assert-ProjectPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    $prefix = $projectRoot.TrimEnd('\') + '\'
    if (!$full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Build path escaped the project: $full"
    }
    $parent = $full
    while ($parent -ne $projectRoot) {
        if (Test-Path -LiteralPath $parent) {
            $item = Get-Item -LiteralPath $parent -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Build path contains a reparse point: $parent"
            }
        }
        $parent = Split-Path -Path $parent -Parent
    }
    return $full
}

function Clear-BuildDirectory([string]$Path) {
    $target = Assert-ProjectPath $Path
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

Push-Location -LiteralPath $projectRoot
try {
    & $Python -c 'import PyInstaller, sqlite_vec, webview; print("PyInstaller", PyInstaller.__version__)'
    if ($LASTEXITCODE -ne 0) {
        throw 'Install requirements-build.txt in the selected Python environment before building.'
    }

    $buildRoot = Assert-ProjectPath (Join-Path $projectRoot 'build\windows')
    $output = Assert-ProjectPath (Join-Path $projectRoot 'dist\FileAssistant')
    $publishedExe = Join-Path $output 'FileAssistant.exe'
    if (Get-Process -Name FileAssistant -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $publishedExe }) {
        throw 'Exit the running copy of FileAssistant from its tray menu before rebuilding.'
    }
    Clear-BuildDirectory $buildRoot
    $stageRoot = Join-Path $buildRoot 'dist'
    & $Python -m PyInstaller --noconfirm --clean --workpath (Join-Path $buildRoot 'work') `
        --distpath $stageRoot (Join-Path $projectRoot 'file_assistant.spec')
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    $stage = Join-Path $stageRoot 'FileAssistant'
    $internal = Join-Path $stage '_internal'
    foreach ($file in @('ui\index.html', 'ui\app.js', 'ui\styles.css', 'assets\tray.ico', 'sqlite_vec\vec0.dll',
                        'pythonnet\runtime\Python.Runtime.dll',
                        'webview\lib\Microsoft.Web.WebView2.Core.dll', 'webview\lib\Microsoft.Web.WebView2.WinForms.dll')) {
        if (!(Test-Path -LiteralPath (Join-Path $internal $file) -PathType Leaf)) {
            throw "Missing packaged resource: $file"
        }
    }
    if (!(Get-ChildItem -LiteralPath (Join-Path $internal 'webview\lib\runtimes') -Recurse -File -Filter 'WebView2Loader.dll')) {
        throw 'Missing WebView2Loader.dll'
    }
    $unexpected = Get-ChildItem -LiteralPath $internal -Recurse -File | Where-Object {
        $_.Extension -in '.onnx', '.gguf', '.ort', '.safetensors' -or $_.Name -eq 'llama-server.exe'
    } | Select-Object -First 1
    if ($unexpected) { throw "Model or external executable leaked into _internal: $($unexpected.FullName)" }

    New-Item -ItemType Directory -Force -Path $output | Out-Null
    $publishedInternal = Assert-ProjectPath (Join-Path $output '_internal')
    $publishedExe = Assert-ProjectPath $publishedExe
    $stageExe = Assert-ProjectPath (Join-Path $stage 'FileAssistant.exe')
    $smoke = Start-Process -FilePath $stageExe -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru
    if ($smoke.ExitCode -ne 0) { throw "Staged package smoke test failed ($($smoke.ExitCode))" }
    if (Get-Process -Name FileAssistant -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $publishedExe }) {
        throw 'Exit FileAssistant before publishing the staged package.'
    }
    # Move only program files during the swap. Never archive a release.
    $swap = Assert-ProjectPath (Join-Path $buildRoot 'swap')
    New-Item -ItemType Directory -Path $swap | Out-Null
    $oldExe = Join-Path $swap 'FileAssistant.exe'
    $oldInternal = Join-Path $swap '_internal'
    $installedInternal = $false
    try {
        if (Test-Path -LiteralPath $publishedExe) {
            Move-Item -LiteralPath $publishedExe -Destination $oldExe
        }
        if (Test-Path -LiteralPath $publishedInternal) {
            Move-Item -LiteralPath $publishedInternal -Destination $oldInternal
        }
        Move-Item -LiteralPath (Assert-ProjectPath $internal) -Destination $publishedInternal
        $installedInternal = $true
        Move-Item -LiteralPath $stageExe -Destination $publishedExe
    } catch {
        if ($installedInternal) { Move-Item -LiteralPath $publishedInternal -Destination $internal }
        if (Test-Path -LiteralPath $oldInternal) { Move-Item -LiteralPath $oldInternal -Destination $publishedInternal }
        if (Test-Path -LiteralPath $oldExe) { Move-Item -LiteralPath $oldExe -Destination $publishedExe }
        Remove-Item -LiteralPath $swap
        throw
    }
    Clear-BuildDirectory $swap
    foreach ($name in @('models', 'bin')) {
        New-Item -ItemType Directory -Force -Path (Assert-ProjectPath (Join-Path $output $name)) | Out-Null
    }

    @'
本地文件助手（Windows 便携版）

1. 将整个 FileAssistant 目录放在当前用户可写的位置，双击 FileAssistant.exe。
2. 需要本机预装 Microsoft Edge WebView2 Runtime。离线环境可提前准备对应架构的独立安装程序。
3. 初次运行后会创建 data\config.json 和 logs\file_assistant.log。关窗后可从托盘唤回或退出。
4. 将 GGUF、ONNX 和 tokenizer 文件放进 models\，将 llama-server.exe 及其配套 DLL 放进 bin\。
5. 退出托盘程序后编辑 data\config.json。例如将 llama_server_bin 设为 "bin/llama-server.exe"，
   将 llm_model_path 设为 "models/llama/model.gguf"，OCR 需配置检测、识别、分类三个本地文件。
6. 不配置模型也可扫描、检索、查重和回滚。更新软件时保留 data\、logs\、models\ 和 bin\。
7. 无界面自检可运行 FileAssistant.exe --smoke-test，通过日志查看结果，退出码 0 表示成功。
'@ | Set-Content -LiteralPath (Assert-ProjectPath (Join-Path $output 'README_USER.txt')) -Encoding UTF8

    $size = (Get-ChildItem -LiteralPath $output -File -Recurse | Measure-Object Length -Sum).Sum
    Write-Host ('Build complete: {0} ({1:N1} MiB including existing portable state)' -f $output, ($size / 1MB))
} finally {
    Pop-Location
}
