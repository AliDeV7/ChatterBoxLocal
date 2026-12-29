from pathlib import Path
import os, sys, struct, subprocess, inspect
from importlib import metadata

ROOT = Path(__file__).resolve().parent
MODEL = ROOT/'models'/'v3'
FILES = {'t3_mtl23ls_v3.safetensors':2143989928,'s3gen.pt':1057165844,'ve.pt':5698626,'conds.pt':107374,'grapheme_mtl_merged_expanded_v1.json':69989,'Cangjie5_TC.json':1920163}


def check():
    os.chdir(ROOT)
    for var, name in {'TEMP':'temp','TMP':'temp','TMPDIR':'temp','HF_HOME':'cache/hf','HF_HUB_CACHE':'cache/hf/hub','TORCH_HOME':'cache/torch','GRADIO_TEMP_DIR':'temp/gradio','NUMBA_CACHE_DIR':'cache/numba','XDG_CACHE_HOME':'cache','CUDA_CACHE_PATH':'cache/cuda','MPLCONFIGDIR':'cache/mpl','PIP_CACHE_DIR':'cache/pip','GRADIO_EXAMPLES_CACHE':'cache/examples'}.items():
        path = ROOT/name
        path.mkdir(exist_ok=True, parents=True)
        os.environ[var] = str(path)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', GRADIO_ANALYTICS_ENABLED='False', GRADIO_SHARE='False', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    errors = []
    if sys.version_info[:2] != (3,11) or struct.calcsize('P')!=8:
        errors.append('Use 64-bit Python 3.11 for .venv.')
    for name, size in FILES.items():
        p = MODEL/name
        if not p.is_file(): errors.append(f'Missing: {p}')
        elif p.stat().st_size != size: errors.append(f'Wrong size: {p} (expected {size} bytes). Check download-urls.txt.')
    for pkg, target in [('torch','2.6.0+cu124'),('torchaudio','2.6.0+cu124'),('gradio','6.8.0'),('chatterbox-tts',None),('soundfile',None),('resemble-perth',None),('numpy',None)]:
        try:
            found = metadata.version(pkg)
            if target and found!=target: errors.append(f'{pkg}: found {found}, need {target}')
        except metadata.PackageNotFoundError:
            errors.append(f'Missing package: {pkg} {target or ""}')
    if subprocess.run([sys.executable,'-m','pip','check']).returncode:
        errors.append('Package dependencies failed pip check. See above.')
    try:
        import torch, torchaudio
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        print('GPU:',torch.cuda.get_device_name(0),'| PyTorch CUDA:',torch.version.cuda)
    except Exception as e: errors.append(f'GPU / torch check failed: {e}')
    try:
        import gradio, soundfile, perth
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS
        if not callable(getattr(perth,'PerthImplicitWatermarker',None)): errors.append('Missing PerthImplicitWatermarker.')
        if 't3_model' not in inspect.signature(TTS.from_local).parameters: errors.append('Old Chatterbox package: install the GitHub V3 revision in README.txt.')
    except Exception as e: errors.append(f'Import check failed: {e}')
    if errors:
        print('\n'.join('ERROR: '+s for s in errors))
        sys.exit('Stopped. Nothing installed or downloaded. See README.txt.')
    print('Preflight OK (file sizes, dependencies, GPU).')
    if '--check' in sys.argv: sys.exit(0)
