ChatterLocal V3 - Windows, Python 3.11 x64, Git for Windows on PATH.
Extract in G:\ChatterboxMultilingual\ChatterLocal. Replace ALL old scripts, including Install.bat (now checks only). Keep reference.wav and outputs. Check.bat never downloads; Start.bat checks then loads local weights. No automatic installers.

Manual setup in PowerShell. Repeat first TWO lines in every new terminal to keep pip downloads/temp on G. If scripts are blocked, review Paths.ps1 and enter its commands manually, replacing $PSScriptRoot with (Get-Location).Path.

cd G:\ChatterboxMultilingual\ChatterLocal
. .\Paths.ps1
py -3.11 --version
git --version
# Skip venv creation if your existing local .venv already uses 64-bit Python 3.11:
py -3.11 -m venv .venv

# ONLINE, only at your chosen time. Stop if any command fails. Skip the torch installation if the exact CUDA builds are already installed.
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install "chatterbox-tts @ https://github.com/resemble-ai/chatterbox/archive/cc812d31d4a9b05452a1b906b086f5417a4cbd4a.zip" soundfile
# If a PyPI version of chatterbox-tts 0.1.7 is already installed and preflight reports 'Old Chatterbox package', uninstall ONLY chatterbox-tts and repeat the last installation command:
# .\.venv\Scripts\python.exe -m pip uninstall chatterbox-tts

Manually save the six files listed in download-urls.txt to models\v3 without renaming. Do not use Save Page As. Size check is not a checksum. Set the browser download folder to G before downloading. Check.bat then Start.bat. Open http://127.0.0.1:7860. Do not use the old launcher. Outputs saved to outputs. No system-wide settings changed.
