from preflight import check, MODEL
check()
from pathlib import Path
from datetime import datetime
import json, os, random, re, shutil, subprocess, tempfile, time, traceback
import numpy as np
import torch
import soundfile as sf
import gradio as gr
from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS, SUPPORTED_LANGUAGES

root = Path(__file__).resolve().parent
out = root / 'outputs'
out.mkdir(exist_ok=True)
ref = root / 'reference.wav'
sample = "What if everything you knew about the universe was wrong? For centuries, humanity has been searching for answers to some of the greatest mysteries of existence. But what we're about to discover might change everything."
print('GPU:', torch.cuda.get_device_name(0))
print('Loading local Multilingual V3:', MODEL)
model = TTS.from_local(MODEL, device='cuda', t3_model='v3')


# Exaggeration, CFG, temperature, seed. Language belongs to the script.
PROFILES = {
    'A · Default':          (0.50, 0.50, 0.80, 42),
    'B · Balanced':         (0.50, 0.20, 0.80, 42),
    'C · Calm Narrator':    (0.40, 0.25, 0.70, 42),
    'D · Expressive':       (0.70, 0.30, 0.80, 42),
    'E · Zero CFG':         (0.50, 0.00, 0.80, 42),
    'F · Documentary':      (0.45, 0.10, 0.70, 42),
    'G · Cinematic':        (0.75, 0.15, 0.85, 42),
    'H · Controlled':       (0.50, 0.00, 0.65, 42),
}
DEFAULT = 'B · Balanced'

OUTPUT_FORMATS = {
    'WAV (Lossless 24-bit)': ('wav', None),
    'MP3 · 128k':            ('mp3', '128k'),
    'MP3 · 256k':            ('mp3', '256k'),
    'MP3 · 320k':            ('mp3', '320k'),
}
DEFAULT_FORMAT = 'WAV (Lossless 24-bit)'


def apply_profile(name):
    if name == 'Custom':
        return tuple(gr.skip() for _ in range(4))
    return PROFILES[name]


MONTHS = 'January February March April May June July August September October November December'.split()


def safe_name(value, default, limit):
    return re.sub(r'[^\w .-]+', '-', (value or '').strip())[:limit].strip(' .') or default


FFMPEG_CANDIDATES = (
    root / 'tools' / 'ffmpeg.exe',
    Path(r'C:\Program Files\EibolSoft\FFmpeg Batch AV Converter\ffmpeg.exe'),
)


def find_ffmpeg():
    found = shutil.which('ffmpeg')
    if found:
        return found
    for path in FFMPEG_CANDIDATES:
        if path.is_file():
            return str(path)
    return None


def prepare_audio(audio):
    try:
        sf.info(audio)
        return audio, None
    except Exception:
        pass
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise gr.Error(f'Cannot read audio file "{Path(audio).name}": unsupported format and ffmpeg was not found.')
    tmp_dir = root / 'temp'
    tmp_dir.mkdir(exist_ok=True, parents=True)
    fd, tmp_name = tempfile.mkstemp(prefix='chatter_ref_', suffix='.wav', dir=tmp_dir)
    os.close(fd)
    tmp_wav = Path(tmp_name)
    try:
        res = subprocess.run(
            [ffmpeg, '-y', '-i', str(audio), '-vn', '-ac', '1', '-ar', '24000', '-acodec', 'pcm_s16le', str(tmp_wav)],
            capture_output=True, text=True, encoding='utf-8', errors='replace'
        )
    except Exception as e:
        tmp_wav.unlink(missing_ok=True)
        raise gr.Error(f'Failed to run ffmpeg for "{Path(audio).name}": {e}')
    if res.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size == 0:
        tmp_wav.unlink(missing_ok=True)
        detail = (res.stderr or res.stdout or 'unknown ffmpeg error').strip().splitlines()[-1]
        raise gr.Error(f'Audio conversion failed for "{Path(audio).name}": {detail}')
    print('Converted reference audio with ffmpeg:', tmp_wav.name)
    return str(tmp_wav), tmp_wav


def save_audio(path, y, sr, out_format):
    ext, bitrate = OUTPUT_FORMATS.get(out_format, ('wav', None))
    if ext == 'wav':
        sf.write(path, y, sr, subtype='PCM_24')
        return
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise gr.Error(f'Cannot save {out_format}: ffmpeg was not found.')
    tmp_dir = root / 'temp'
    tmp_dir.mkdir(exist_ok=True, parents=True)
    fd, tmp_name = tempfile.mkstemp(prefix='chatter_out_', suffix='.wav', dir=tmp_dir)
    os.close(fd)
    tmp_wav = Path(tmp_name)
    try:
        sf.write(tmp_wav, y, sr, subtype='PCM_24')
        res = subprocess.run(
            [ffmpeg, '-y', '-i', str(tmp_wav), '-vn', '-ar', '48000', '-codec:a', 'libmp3lame', '-b:a', bitrate, str(path)],
            capture_output=True, text=True, encoding='utf-8', errors='replace'
        )
    except Exception as e:
        Path(path).unlink(missing_ok=True)
        raise gr.Error(f'Failed to encode {out_format}: {e}')
    finally:
        tmp_wav.unlink(missing_ok=True)
    if res.returncode != 0 or not Path(path).is_file() or Path(path).stat().st_size == 0:
        Path(path).unlink(missing_ok=True)
        detail = (res.stderr or res.stdout or 'unknown ffmpeg error').strip().splitlines()[-1]
        raise gr.Error(f'Audio encoding failed ({out_format}): {detail}')


def render(audio, text, lang, speaker, sample_name, out_format, profile, ex, cfg, temp, seed, batch=False):
    if batch:
        jobs = PROFILES
    else:
        values = (ex, cfg, temp, seed)
        if profile != 'Custom' and values != PROFILES[profile]:
            raise gr.Error('Settings are changing. Wait for the sliders to update, then try again.')
        jobs = {profile: values}
    label = safe_name(speaker, 'Voice', 32)
    source = safe_name((sample_name or '').strip() or Path(audio or '').stem, 'Sample', 48)
    today = datetime.now()
    run = out / f'{today.day:02}_{MONTHS[today.month-1]}_{today.year} _ {label}'
    try:
        for name, params in jobs.items():
            print('Rendering:', name)
            path, details = generate(audio, text, lang, *params, out_format, run, label, source, name)
            yield path, f'{name} | {details}'
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f'{type(e).__name__}: {e}')


def generate(audio, text, lang, ex, cfg, temp, seed, out_format, run, label, source, name):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not audio or not lines:
        raise gr.Error('Select your own reference recording and enter text.')
    if any(len(s) > 300 for s in lines):
        raise gr.Error('Split long paragraphs into lines of at most 300 characters.')
    ext, _ = OUTPUT_FORMATS.get(out_format, ('wav', None))
    if ext != 'wav' and not find_ffmpeg():
        raise gr.Error(f'Cannot save {out_format}: ffmpeg was not found.')
    seed = int(seed or 0)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    audio_path, tmp_wav = prepare_audio(audio)
    try:
        model.prepare_conditionals(audio_path, exaggeration=ex)
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    slug = name.replace(' · ', '-').replace(' ', '-')
    run.mkdir(parents=True, exist_ok=True)
    settings = dict(sample=source, speaker=label, profile=name, text=text, language=lang, output_format=out_format, exaggeration=ex, cfg_weight=cfg, temperature=temp, seed=seed)
    base = f'{source}_{label}_{slug}'
    index = 1
    while True:
        stem = base if index == 1 else f'{base}_{index:02}'
        target = run / f'{stem}.{ext}'
        if not target.exists() and not any(run.glob(f'{stem}_part-*.*')):
            try:
                with (run / f'{stem}.json').open('x', encoding='utf8') as f:
                    json.dump(settings, f, indent=2, ensure_ascii=False)
                break
            except FileExistsError:
                pass
        index += 1
    pieces = []
    for n, line in enumerate(lines, 1):
        print(f'Generating {n}/{len(lines)}')
        y = model.generate(line, language_id=lang, exaggeration=ex, cfg_weight=cfg, temperature=temp).detach().cpu().numpy().reshape(-1)
        y = y * (0.98 / max(0.98, float(np.max(np.abs(y)))))
        if pieces:
            pieces.append(np.zeros(int(model.sr * 0.25), dtype=np.float32))
        pieces.append(y)
        if len(lines)>1:
            save_audio(run/f'{stem}_part-{n:03}.{ext}', y, model.sr, out_format)
    save_audio(target, np.concatenate(pieces), model.sr, out_format)
    size_kb = target.stat().st_size / 1024
    size_str = f'{size_kb/1024:.2f} MB' if size_kb >= 1024 else f'{size_kb:.0f} KB'
    return str(target), f'{time.perf_counter()-start:.1f} s | {size_str} ({out_format}) | Peak PyTorch allocation: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | {target}'


CSS = r'''
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;
  padding: clamp(12px, 2.2vw, 32px) !important; box-sizing: border-box;}
#mast .brand {display:flex; align-items:center; gap:14px; padding:0 0 8px;}
#mast svg {width:44px; height:44px; flex:none; border-radius:14px; background:#122f33; color:#62ead5;}
#mast h1 {font:700 clamp(21px, 2.5vw, 28px)/1.2 'Segoe UI',sans-serif; letter-spacing:-.7px; margin:0; color:var(--body-text-color);}
#mast small {font:500 13px/1.6 'Segoe UI',sans-serif; color:var(--body-text-color-subdued);}
#mast .badge {margin-left:auto; padding:6px 12px; border-radius:24px; background:#113732; color:#7bf1d7; font:600 12px/1.5 'Segoe UI',sans-serif;}
#workspace {display:grid !important; grid-template-columns:minmax(340px, 4fr) minmax(0, 7fr); gap:20px; align-items:start;}
#workspace .panel {min-width:0 !important; gap:14px; padding:clamp(14px,1.6vw,22px); background:var(--block-background-fill); border:1px solid var(--block-border-color); border-radius:18px; box-sizing:border-box;}
#workspace h2 {font-size:18px; letter-spacing:-.3px; margin:0;}
#workspace h2 span {display:inline-block; margin-right:10px; color:var(--color-accent); font:600 13px/1.5 monospace;}
#workspace .form {min-width:0 !important;}
#fields {gap:12px;}
#profiles .wrap {display:grid !important; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:6px;}
#profiles label:has(input[type=radio]) {border-radius:9px; padding:9px; font-weight:600;}
#profiles label:has(input:checked) {background:#113732; border-color:#39bea6;}
#profiles label:has(input:checked) span {color:#87ffe4 !important;}
#script textarea {font: 16px/1.65 'Segoe UI',sans-serif !important; padding:14px; height:clamp(185px,26vh,330px) !important; overflow-y:auto !important; resize:vertical; unicode-bidi:plaintext;}
#render {border:none; border-radius:11px; min-height:48px; background:#5de3c5; color:#072521; font-size:16px; font-weight:700;}
#render:hover {background:#85f7db;}
#details textarea {font:13px/1.55 Consolas,monospace; overflow-wrap:anywhere;}
@media(max-width: 880px){#workspace {grid-template-columns:minmax(0,1fr); gap:14px;} #mast .badge {display:none;}}
@media(max-width: 480px){#workspace .panel {padding:10px;gap:10px;} #mast .brand {gap:9px;} #mast small{font-size:12px;}}
'''

with gr.Blocks(title='ChatterLocal | Narration Studio') as ui:
    gr.HTML('''<div class="brand">
        <svg viewBox="0 0 44 44" aria-hidden="true"><path d="M10 20v4m6-10v16m6-22v28m6-20v12m6-9v6" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>
        <div><h1>Narration Studio</h1><small>Chatterbox Multilingual V3</small></div>
        <div class="badge">● &nbsp; Local GPU &nbsp; / &nbsp; CUDA</div></div>''', elem_id='mast')
    with gr.Row(elem_id='workspace'):
        with gr.Column(min_width=0, elem_classes=['panel']):
            gr.HTML('<h2><span>01</span>Voice &amp; settings</h2>')
            audio = gr.Audio(value=str(ref) if ref.exists() else None, type='filepath', label='Reference voice', sources=['upload','microphone'])
            speaker = gr.Textbox(label='Speaker ID (optional, for filenames)', placeholder='e.g. Ali-01')
            sample_name = gr.Textbox(label='Sample Name (optional, without extension)', placeholder='Blank = reference filename')
            initial = PROFILES[DEFAULT]
            with gr.Row(elem_id='fields'):
                lang = gr.Dropdown(choices=[(f'{name} ({code})', code) for code, name in SUPPORTED_LANGUAGES.items()], value='en', label='Output language', min_width=140, scale=3)
                seed = gr.Number(value=initial[3], precision=0, minimum=0, maximum=2147483647, label='Seed', min_width=100, scale=2)
            ex = gr.Slider(0.25, 1.5, value=initial[0], step=0.05, label='Exaggeration')
            cfg = gr.Slider(0, 1, value=initial[1], step=0.05, label='CFG / Pace')
            temp = gr.Slider(0.1, 1.2, value=initial[2], step=0.05, label='Temperature')
            out_format = gr.Dropdown(choices=list(OUTPUT_FORMATS.keys()), value=DEFAULT_FORMAT, label='Output format & bitrate')
        with gr.Column(min_width=0, elem_classes=['panel']):
            gr.HTML('<h2><span>02</span>Script</h2>')
            text = gr.Textbox(label='One passage per line · Up to 300 characters per line', value=sample, lines=7, max_lines=14, elem_id='script')
            profile = gr.Radio([*PROFILES, 'Custom'], value=DEFAULT, label='Voice profile · Presets reset seed to 42', elem_id='profiles')
            button = gr.Button('Generate & save audio', variant='primary', elem_id='render')
            batch_button = gr.Button('Generate & save ALL 8 presets (A–H)')
            gr.HTML('<h2><span>03</span>Latest render</h2>')
            result = gr.Audio(label='Narration', interactive=False)
            status = gr.Textbox(label='Render details & file path', placeholder='Audio files are saved in the outputs folder.', lines=2, max_lines=4, interactive=False, elem_id='details')
    controls = [ex, cfg, temp, seed]
    profile.input(apply_profile, profile, controls, queue=False, show_progress='hidden', trigger_mode='always_last')
    for field in controls:
        field.input(lambda: 'Custom', None, profile, queue=False, show_progress='hidden')
    inputs = [audio, text, lang, speaker, sample_name, out_format, profile, *controls]
    for action, is_batch in [(button, False), (batch_button, True)]:
        action.click(render, [*inputs, gr.State(is_batch)], [result, status], concurrency_id='gpu', concurrency_limit=1)
ui.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=True, show_error=True,
          css=CSS, theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate', font=['Segoe UI', 'Arial', 'sans-serif'], font_mono=['Consolas', 'monospace']), footer_links=[])
