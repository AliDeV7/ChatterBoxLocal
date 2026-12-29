from preflight import check, MODEL
check()
from pathlib import Path
from datetime import datetime
import json, random, time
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


def generate(audio, text, lang, ex, cfg, temp, seed):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not audio or not lines:
        raise gr.Error('Select your own reference recording and enter text.')
    if any(len(s) > 300 for s in lines):
        raise gr.Error('Split long paragraphs into lines of at most 300 characters.')
    seed = int(seed or 0)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    run = out / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run.mkdir()
    settings = dict(text=text, language=lang, exaggeration=ex, cfg_weight=cfg, temperature=temp, seed=seed)
    (run/'settings.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf8')
    pieces = []
    model.prepare_conditionals(audio, exaggeration=ex)
    for n, line in enumerate(lines, 1):
        print(f'Generating {n}/{len(lines)}')
        y = model.generate(line, language_id=lang, exaggeration=ex, cfg_weight=cfg, temperature=temp).detach().cpu().numpy().reshape(-1)
        y = y * (0.98 / max(0.98, float(np.max(np.abs(y)))))
        if pieces:
            pieces.append(np.zeros(int(model.sr * 0.25), dtype=np.float32))
        pieces.append(y)
        if len(lines)>1:
            sf.write(run/f'{n:03}.wav', y, model.sr, subtype='PCM_24')
    target = run/'narration.wav'
    sf.write(target, np.concatenate(pieces), model.sr, subtype='PCM_24')
    return str(target), f'{time.perf_counter()-start:.1f} s | Peak PyTorch allocation: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | {target}'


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
            with gr.Row(elem_id='fields'):
                lang = gr.Dropdown(choices=[(f'{name} ({code})', code) for code, name in SUPPORTED_LANGUAGES.items()], value='en', label='Language', min_width=140, scale=3)
                seed = gr.Number(value=42, precision=0, minimum=0, maximum=2147483647, label='Seed', min_width=100, scale=2)
            ex = gr.Slider(0.25, 1.5, value=0.5, step=0.05, label='Exaggeration')
            cfg = gr.Slider(0, 1, value=0.2, step=0.05, label='CFG / Pace')
            temp = gr.Slider(0.1, 1.2, value=0.8, step=0.05, label='Temperature')
        with gr.Column(min_width=0, elem_classes=['panel']):
            gr.HTML('<h2><span>02</span>Script</h2>')
            text = gr.Textbox(label='One passage per line · Up to 300 characters per line', value=sample, lines=7, max_lines=14, elem_id='script')
            button = gr.Button('Generate & save WAV', variant='primary', elem_id='render')
            gr.HTML('<h2><span>03</span>Playback</h2>')
            result = gr.Audio(label='Narration', interactive=False)
            status = gr.Textbox(label='Render details & file path', placeholder='WAV files are saved in the outputs folder.', lines=2, max_lines=4, interactive=False, elem_id='details')
    button.click(generate, [audio, text, lang, ex, cfg, temp, seed], [result, status], concurrency_limit=1)
ui.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=True, show_error=True,
          css=CSS, theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate', font=['Segoe UI', 'Arial', 'sans-serif'], font_mono=['Consolas', 'monospace']), footer_links=[])
