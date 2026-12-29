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


with gr.Blocks() as ui:
    gr.Markdown('# Chatterbox Multilingual V3 | Local narration')
    audio = gr.Audio(value=str(ref) if ref.exists() else None, type='filepath', label='Your reference voice', sources=['upload','microphone'])
    text = gr.Textbox(label='Script | One short passage per line', value=sample, lines=5)
    with gr.Row():
        lang = gr.Dropdown(choices=list(SUPPORTED_LANGUAGES), value='en', label='Output language')
        seed = gr.Number(value=42, precision=0, minimum=0, maximum=2147483647, label='Seed')
    with gr.Row():
        ex = gr.Slider(0.25, 1.5, value=0.5, step=0.05, label='Exaggeration')
        cfg = gr.Slider(0, 1, value=0.2, step=0.05, label='CFG / Pace')
        temp = gr.Slider(0.1, 1.2, value=0.8, step=0.05, label='Temperature')
    button = gr.Button('Generate and save WAV', variant='primary')
    result = gr.Audio(label='Result', interactive=False)
    status = gr.Textbox(label='Saved locally', interactive=False)
    button.click(generate, [audio, text, lang, ex, cfg, temp, seed], [result, status], concurrency_limit=1)
ui.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=True, show_error=True)
