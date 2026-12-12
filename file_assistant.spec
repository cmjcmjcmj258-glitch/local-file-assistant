# -*- mode: python ; coding: utf-8 -*-
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules


root = Path(SPECPATH)
datas = [(str(root / 'ui'), 'ui'), (str(root / 'assets' / 'tray.ico'), 'assets')]
datas += collect_data_files('webview', includes=['js/**', 'lib/**'])
binaries = collect_dynamic_libs('sqlite_vec')
if not any(Path(src).name.lower() == 'vec0.dll' for src, _ in binaries):
    raise RuntimeError('sqlite_vec/vec0.dll was not found in the build environment')

hiddenimports = [
    'uvicorn.logging', 'uvicorn.loops.asyncio', 'uvicorn.loops.auto',
    'uvicorn.protocols.http.auto', 'uvicorn.protocols.http.h11_impl',
    'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan.on',
    'webview.platforms.winforms', 'webview.platforms.edgechromium',
    'pystray._win32', 'pynput.keyboard._win32', 'pynput.mouse._win32',
    'watchdog.observers.read_directory_changes',
    'send2trash.win.modern', 'pythoncom', 'pywintypes', 'win32com.shell.shell', 'win32com.shell.shellcon',
]
for package in ('onnxruntime', 'tokenizers', 'rapidocr_onnxruntime'):
    if find_spec(package) is not None:
        hiddenimports += collect_submodules(package, filter=lambda name: not any(
            segment in name.split('.') for segment in ('tests', 'tools', 'quantization', 'transformers', 'training')
        ))
        binaries += collect_dynamic_libs(package)
        datas += collect_data_files(package, excludes=['**/models/**', '**/*.onnx', '**/*.gguf', '**/*.ort'])

a = Analysis(
    [str(root / 'app.py')], pathex=[str(root)], binaries=binaries, datas=datas,
    hiddenimports=hiddenimports,
    excludes=['torch', 'torchvision', 'torchaudio', 'tensorflow', 'pytest', '_pytest',
              'tkinter', '_tkinter', 'IPython', 'matplotlib', 'pandas', 'scipy',
              'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'cefpython3',
              'huggingface_hub', 'transformers', 'fastembed', 'pymupdf4llm', 'pymupdf_layout'],
    noarchive=False,
)


def external_only(entry):
    dest = Path(entry[0])
    return (dest.parts[0].lower() in {'data', 'logs', 'models', 'bin'}
            or dest.suffix.lower() in {'.onnx', '.gguf', '.ort', '.safetensors', '.pt', '.pth'}
            or dest.name.lower() == 'llama-server.exe'
            or 'mupdf-devel' in dest.parts
            or (dest.name.lower().startswith('opencv_videoio_ffmpeg') and dest.suffix.lower() == '.dll'))


a.datas = [entry for entry in a.datas if not external_only(entry)]
a.binaries = [entry for entry in a.binaries if not external_only(entry)]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FileAssistant',
          console=False, icon=str(root / 'assets' / 'tray.ico'), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='FileAssistant')
