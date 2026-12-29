from preflight import check, MODEL
check()
from pathlib import Path
from datetime import datetime
import base64, json, os, random, re, shutil, subprocess, tempfile, threading, time, traceback
import numpy as np
import torch
import soundfile as sf
import gradio as gr
from chatterbox.mtl_tts import ChatterboxMultilingualTTS as TTS, SUPPORTED_LANGUAGES
from chatterbox.vc import ChatterboxVC

root = Path(__file__).resolve().parent
out = root / 'outputs'
out.mkdir(exist_ok=True)
voices_dir = root / 'voices'
voices_dir.mkdir(exist_ok=True)
ref = root / 'reference.wav'
sample = "What if everything you knew about the universe was wrong? For centuries, humanity has been searching for answers to some of the greatest mysteries of existence. But what we're about to discover might change everything."
print('GPU:', torch.cuda.get_device_name(0))
print('Loading local Multilingual V3:', MODEL)
model = TTS.from_local(MODEL, device='cuda', t3_model='v3')
# Reuse the already-loaded S3Gen weights so VC uses zero extra VRAM or downloads.
vc_model = ChatterboxVC(model.s3gen, device=model.device)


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

# Map lowercase tag aliases (e.g. [D], [calm], [expressive]) to profile names.
TAG_ALIASES = {}
for _pname in PROFILES:
    _letter, _label = [p.strip() for p in _pname.split('·', 1)]
    TAG_ALIASES[_letter.lower()] = _pname
    TAG_ALIASES[_label.lower()] = _pname
    TAG_ALIASES[_pname.lower()] = _pname
TAG_ALIASES['calm'] = 'C · Calm Narrator'
TAG_ALIASES['doc'] = 'F · Documentary'
TAG_ALIASES['zero'] = 'E · Zero CFG'
TAG_ALIASES['custom'] = 'Custom'

AUDIO_EXTS = {'.wav', '.mp3', '.ogg', '.flac', '.m4a', '.3gp', '.aac', '.opus'}
PAUSE_RE = re.compile(r'\[pause[:\s]+(\d+(?:\.\d+)?)\s*(ms|s)?\]', re.IGNORECASE)
TAG_RE = re.compile(r'^\[([^\]]+)\]\s*')


def list_saved_voices():
    if not voices_dir.is_dir():
        return []
    return sorted(p.name for p in voices_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def save_voice_sample(audio, voice_name):
    if not audio:
        raise gr.Error('Upload or record a reference voice first.')
    stem = safe_name(voice_name or Path(audio).stem, 'VoiceSample', 48)
    target = voices_dir / f'{stem}.wav'
    audio_path, tmp_wav = prepare_audio(audio)
    try:
        data, sr = sf.read(audio_path, dtype='float32')
        sf.write(target, data, sr, subtype='PCM_24')
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    choices = list_saved_voices()
    return gr.update(choices=choices, value=target.name), f'Saved sample: {target.name}'


def load_saved_voice(filename):
    if not filename:
        return gr.skip()
    path = voices_dir / filename
    if not path.is_file():
        raise gr.Error(f'Saved sample not found: {filename}')
    return str(path)


def delete_saved_voice(filename):
    if not filename:
        raise gr.Error('Select a saved sample to delete.')
    path = voices_dir / filename
    if path.is_file():
        path.unlink()
    choices = list_saved_voices()
    return gr.update(choices=choices, value=None), f'Deleted sample: {filename}'


def build_font_css():
    font_dir = root / 'assets' / 'fonts' / 'yekan-bakh'
    specs = [
        ('YekanBakhFaNum-Regular.woff2', 400),
        ('YekanBakhFaNum-Medium.woff2',  500),
        ('YekanBakhFaNum-Bold.woff2',    700),
    ]
    rules = []
    for filename, weight in specs:
        fpath = font_dir / filename
        if fpath.is_file():
            b64 = base64.b64encode(fpath.read_bytes()).decode('ascii')
            rules.append(
                f"@font-face {{ font-family: 'YekanBakh'; src: url('data:font/woff2;base64,{b64}') format('woff2'); "
                f"font-weight: {weight}; font-style: normal; font-display: swap; }}"
            )
    return '\n'.join(rules)


TAG_HELP = [
    ('[Default]',     'پیش‌فرض مدل — متعادل برای تست اولیه (EX 0.50 · CFG 0.50 · T 0.80)'),
    ('[Balanced]',    'روان و طبیعی — بهترین انتخاب برای بیشتر بخش‌های ویدیو (EX 0.50 · CFG 0.20 · T 0.80)'),
    ('[Calm]',        'آرام، جدی و مطمئن — مناسب توضیح‌های عمیق و جمع‌بندی (EX 0.40 · CFG 0.25 · T 0.70)'),
    ('[Expressive]',  'پرانرژی و احساسی‌تر — مناسب نقاط اوج و داستان‌گویی (EX 0.70 · CFG 0.30 · T 0.80)'),
    ('[Zero CFG]',    'بدون فشار CFG — آزادترین ریتم و کمترین حس رباتیک (EX 0.50 · CFG 0.00 · T 0.80)'),
    ('[Documentary]', 'لحن مستند و حرفه‌ای — دقیق برای اطلاعات و آموزش (EX 0.45 · CFG 0.10 · T 0.70)'),
    ('[Cinematic]',   'سینمایی و حماسی — عالی برای هوک و شروع ویدیو (EX 0.75 · CFG 0.15 · T 0.85)'),
    ('[Controlled]',  'کنترل‌شده و کم‌خطا — مناسب متن‌های حساس و طولانی (EX 0.50 · CFG 0.00 · T 0.65)'),
    ('[Custom]',      'بازگشت به مقادیر دستی فعلی روی اسلایدرها'),
    ('[pause 0.8]',   'ایجاد مکث سفارشی (۰ تا ۱۰ ثانیه) قبل از جمله بعدی — مثال: [pause 500ms]'),
]


def make_insert_js(tag):
    # Inserts tag at the current cursor/selection inside #script textarea
    tag_js = json.dumps(tag)
    return f"""(current) => {{
        const ta = document.querySelector('#script textarea');
        const tag = {tag_js} + ' ';
        if (!ta) return (current || '') + tag;
        const val = ta.value ?? (current || '');
        const start = typeof ta.selectionStart === 'number' ? ta.selectionStart : val.length;
        const end = typeof ta.selectionEnd === 'number' ? ta.selectionEnd : val.length;
        const before = val.slice(0, start);
        const after = val.slice(end);
        const lead = (before.length > 0 && !/[\\s\\n]$/.test(before)) ? ' ' : '';
        const next = before + lead + tag + after;
        const pos = (before + lead + tag).length;
        requestAnimationFrame(() => {{
            ta.focus();
            ta.setSelectionRange(pos, pos);
        }});
        return next;
    }}"""


RESTART_OVERLAY_JS = """() => {
    if (!document.getElementById('chatter-restart-overlay')) {
        const el = document.createElement('div');
        el.id = 'chatter-restart-overlay';
        el.innerHTML = `
            <div class="restart-card" dir="rtl">
                <div class="restart-spinner"></div>
                <div class="restart-title">در حال راه‌اندازی مجدد برنامه...</div>
                <div class="restart-sub">لطفاً چند ثانیه صبر کنید؛ پس از بالا آمدن کامل سرور، این صفحه به‌صورت خودکار تازه‌سازی می‌شود.</div>
            </div>`;
        document.body.appendChild(el);
    }
    const checkUp = () => {
        fetch('/?__ping=' + Date.now(), { cache: 'no-store' })
            .then(r => { if (r.ok) { window.location.reload(); } else { setTimeout(checkUp, 1000); } })
            .catch(() => setTimeout(checkUp, 1000));
    };
    setTimeout(checkUp, 2000);
    return [];
}"""


def restart_app():
    def _exit():
        time.sleep(0.5)
        os._exit(42)
    threading.Thread(target=_exit, daemon=True).start()
    return 'Restarting server...'


def open_output_location(file_path):
    target = Path(os.path.normpath(str(file_path))).resolve() if file_path else None
    if target and target.is_file():
        subprocess.Popen(f'explorer.exe /select,"{target}"')
        return
    if target and target.parent.is_dir():
        os.startfile(str(target.parent))
        return
    out.mkdir(parents=True, exist_ok=True)
    os.startfile(str(out.resolve()))


def script_stats(text):
    raw_lines = [s.strip() for s in (text or '').splitlines() if s.strip()]
    events = parse_script(text or '', 'Custom', (0.5, 0.2, 0.8))
    spoken = [ev[1] for ev in events if ev[0] == 'line']
    pauses = sum(1 for ev in events if ev[0] == 'pause')
    total_chars = sum(len(s) for s in spoken)
    max_len = max((len(s) for s in spoken), default=0)
    if max_len > 300:
        cls, note = 'stat-err', '⚠️ یک یا چند خط از ۳۰۰ کاراکتر بیشتر است!'
    elif max_len >= 250:
        cls, note = 'stat-warn', 'نزدیک سقف ۳۰۰ کاراکتر'
    else:
        cls, note = 'stat-ok', 'مناسب برای تولید'
    pause_html = f'<span>مکث‌های سفارشی: <b>{pauses}</b></span>' if pauses else ''
    return (
        f'<div class="script-stats" dir="rtl">'
        f'<div class="stat-row">'
        f'<span>خط‌های گفتاری: <b>{len(spoken)}</b></span>'
        f'<span>مجموع کاراکتر: <b>{total_chars}</b></span>'
        f'<span class="{cls}">بلندترین خط: <b>{max_len} / 300</b> ({note})</span>'
        f'{pause_html}'
        f'</div>'
        f'<div class="stat-hint">با زدن <code>Enter</code> یا گذاشتن تگ‌ها، هر بخش جداگانه تولید شده و در نهایت همه‌ی بخش‌ها با <b>۰.۲۵ ثانیه</b> سکوت (یا مقدار <code>[pause X]</code>) در <b>یک فایل خروجی واحد</b> به هم متصل می‌شوند. خط‌های خالی نادیده گرفته می‌شوند.</div>'
        f'</div>'
    )


def insert_tag(current_text, tag):
    current = current_text or ''
    if not current.strip():
        new_text = f'{tag} '
    elif current.endswith('\n'):
        new_text = f'{current}{tag} '
    else:
        new_text = f'{current}\n{tag} '
    return new_text, script_stats(new_text)


def param_header(title, hint_html=None):
    hint = ''
    if hint_html:
        hint = (
            f'<span class="hint-wrap" tabindex="0" aria-label="{title} hint">'
            f'<span class="hint-icon">؟</span>'
            f'<span class="hint-pop" dir="rtl">{hint_html}</span>'
            f'</span>'
        )
    return f'<div class="param-head"><span class="param-pill">{title}</span>{hint}</div>'


EX_HINT = (
    '<b>Exaggeration (شدت احساس و بیان)</b><br>'
    '• <b>کم (۰.۲۵ تا ۰.۴۵):</b> لحن آرام‌تر، یکنواخت‌تر و جدی‌تر (مناسب مستند و بخش‌های تحلیلی).<br>'
    '• <b>متوسط (۰.۵۰):</b> طبیعی و متعادل.<br>'
    '• <b>زیاد (۰.۶۵ تا ۱.۰+):</b> احساس و فرازوفرود بیشتر (هوک و داستان‌گویی). مقادیر خیلی بالا ممکن است غیرطبیعی شوند.'
)
CFG_HINT = (
    '<b>CFG / Pace (پایبندی و کنترل ریتم)</b><br>'
    '• <b>کم (۰.۰۰ تا ۰.۲۰):</b> ریتم آزادتر، انسانی‌تر و طبیعی‌تر (کمترین حس رباتیک).<br>'
    '• <b>زیاد (۰.۴۵ تا ۱.۰۰):</b> پایبندی سخت‌گیرانه‌تر به متن و سرعت ثابت‌تر؛ ممکن است لحن کمی خشک شود.'
)
TEMP_HINT = (
    '<b>Temperature (میزان خلاقیت و تنوع)</b><br>'
    '• <b>کم (۰.۱۰ تا ۰.۶۵):</b> اجرای باثبات‌تر، تکراری‌تر و کم‌خطا.<br>'
    '• <b>زیاد (۰.۸۰ تا ۱.۱۰):</b> تنوع بیشتر در ادا کردن جمله‌ها (برای جلوگیری از یکنواختی)، ولی خیلی بالا ممکن است ناپایدار شود.'
)
SEED_HINT = (
    '<b>Seed (بذر تصادفی‌سازی)</b><br>'
    '• عدد شروع تولید صدا را مشخص می‌کند.<br>'
    '• <b>Seed ثابت (مثلاً ۴۲):</b> با متن و تنظیمات یکسان، خروجی تقریباً مشابه و قابل تکرار می‌گیرید.<br>'
    '• <b>عوض کردن Seed:</b> اگر یک جمله تکراری، بی‌احساس یا دارای خطا شد، با تغییر این عدد یک اجرای متفاوت از همان متن تولید می‌شود.<br>'
    '• <b>نکته:</b> با انتخاب پریست‌های آماده (A–H)، این عدد دوباره روی ۴۲ تنظیم می‌شود.'
)


INLINE_TOKEN_RE = re.compile(r'\[([^\]]+)\]')
PAUSE_TOKEN_RE = re.compile(r'^pause[:\s]+(\d+(?:\.\d+)?)\s*(ms|s)?$', re.IGNORECASE)


def script_has_profile_tags(text):
    for m in INLINE_TOKEN_RE.finditer(text or ''):
        if m.group(1).strip().lower() in TAG_ALIASES:
            return True
    return False


def on_script_change(text, current_profile):
    stats_html = script_stats(text)
    if script_has_profile_tags(text):
        note = (
            '<div class="profile-lock-note" dir="rtl">'
            '🔒 تگ‌های لحن داخل متن فعال هستند؛ اولویت با تگ‌ها است و انتخاب پروفایل روی <code>Custom</code> قفل شده است. '
            '(برای باز شدن دوباره، تگ‌های لحن را از متن حذف کنید.)'
            '</div>'
        )
        return stats_html, gr.update(value='Custom', interactive=False), note
    return stats_html, gr.update(interactive=True), ''


def parse_script(text, default_profile, default_params):
    """Parse lines with optional inline or leading [Balanced]/[Calm]/[Custom] profile tags and [pause 0.8] tags.
    Returns a list of ('pause', seconds) and ('line', text, profile_name, (ex, cfg, temp)).
    """
    events = []
    cur_profile = default_profile
    cur_params = default_params  # (ex, cfg, temp)
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        pos = 0
        for m in INLINE_TOKEN_RE.finditer(line):
            token = m.group(1).strip()
            token_lower = token.lower()
            pm = PAUSE_TOKEN_RE.match(token)
            if pm:
                before = line[pos:m.start()].strip()
                if before:
                    events.append(('line', before, cur_profile, cur_params))
                val = float(pm.group(1))
                unit = (pm.group(2) or 's').lower()
                secs = max(0.0, min(10.0, val / 1000.0 if unit == 'ms' else val))
                events.append(('pause', secs))
                pos = m.end()
            elif token_lower in TAG_ALIASES:
                before = line[pos:m.start()].strip()
                if before:
                    events.append(('line', before, cur_profile, cur_params))
                target_profile = TAG_ALIASES[token_lower]
                cur_profile = target_profile
                if target_profile == 'Custom':
                    cur_params = default_params
                else:
                    p = PROFILES[target_profile]
                    cur_params = (p[0], p[1], p[2])
                pos = m.end()
        tail = line[pos:].strip()
        if tail:
            events.append(('line', tail, cur_profile, cur_params))
    return events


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


def save_audio(path, y, sr, out_format, normalize=False):
    ext, bitrate = OUTPUT_FORMATS.get(out_format, ('wav', None))
    if ext == 'wav' and not normalize:
        sf.write(path, y, sr, subtype='PCM_24')
        return
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        reason = f'Cannot save {out_format}' if ext != 'wav' else 'Cannot normalize loudness'
        raise gr.Error(f'{reason}: ffmpeg was not found.')
    tmp_dir = root / 'temp'
    tmp_dir.mkdir(exist_ok=True, parents=True)
    fd, tmp_name = tempfile.mkstemp(prefix='chatter_out_', suffix='.wav', dir=tmp_dir)
    os.close(fd)
    tmp_wav = Path(tmp_name)
    cmd = [ffmpeg, '-y', '-i', str(tmp_wav), '-vn']
    if normalize:
        cmd += ['-af', 'loudnorm=I=-16:TP=-1.5:LRA=11']
    if ext == 'mp3':
        cmd += ['-ar', '48000', '-codec:a', 'libmp3lame', '-b:a', bitrate, str(path)]
    else:
        cmd += ['-ar', str(sr), '-codec:a', 'pcm_s24le', str(path)]
    try:
        sf.write(tmp_wav, y, sr, subtype='PCM_24')
        res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    except Exception as e:
        Path(path).unlink(missing_ok=True)
        raise gr.Error(f'Failed to encode {out_format}: {e}')
    finally:
        tmp_wav.unlink(missing_ok=True)
    if res.returncode != 0 or not Path(path).is_file() or Path(path).stat().st_size == 0:
        Path(path).unlink(missing_ok=True)
        detail = (res.stderr or res.stdout or 'unknown ffmpeg error').strip().splitlines()[-1]
        raise gr.Error(f'Audio encoding failed ({out_format}): {detail}')


def render(audio, text, lang, speaker, sample_name, out_format, normalize, save_parts, profile, ex, cfg, temp, seed, batch=False):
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
            path, details = generate(audio, text, lang, *params, out_format, normalize, save_parts, run, label, source, name, allow_profile_tags=not batch)
            yield path, f'{name} | {details}', path
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f'{type(e).__name__}: {e}')


def generate(audio, text, lang, ex, cfg, temp, seed, out_format, normalize, save_parts, run, label, source, name, allow_profile_tags=True):
    events = parse_script(text, name, (ex, cfg, temp))
    spoken = [ev for ev in events if ev[0] == 'line']
    if not audio or not spoken:
        raise gr.Error('Select your own reference recording and enter text.')
    if any(len(ev[1]) > 300 for ev in spoken):
        raise gr.Error('Split long paragraphs into lines of at most 300 characters.')
    ext, _ = OUTPUT_FORMATS.get(out_format, ('wav', None))
    if (ext != 'wav' or normalize) and not find_ffmpeg():
        raise gr.Error(f'Cannot use {out_format} / loudness normalization: ffmpeg was not found.')
    seed = int(seed or 0)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    audio_path, tmp_wav = prepare_audio(audio)
    pieces = []
    part_idx = 0
    current_ex = None
    try:
        first_ex = spoken[0][3][0] if allow_profile_tags else ex
        model.prepare_conditionals(audio_path, exaggeration=first_ex)
        current_ex = first_ex
        slug = name.replace(' · ', '-').replace(' ', '-')
        run.mkdir(parents=True, exist_ok=True)
        settings = dict(
            sample=source, speaker=label, profile=name, text=text, language=lang,
            output_format=out_format, normalize_loudness=bool(normalize), save_parts=bool(save_parts),
            exaggeration=ex, cfg_weight=cfg, temperature=temp, seed=seed
        )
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
        pending_pause = None
        for ev in events:
            if ev[0] == 'pause':
                pending_pause = ev[1]
                continue
            _, line, line_profile, (line_ex, line_cfg, line_temp) = ev
            if not allow_profile_tags:
                line_profile, line_ex, line_cfg, line_temp = name, ex, cfg, temp
            if line_ex != current_ex:
                model.prepare_conditionals(audio_path, exaggeration=line_ex)
                current_ex = line_ex
            part_idx += 1
            print(f'Generating {part_idx}/{len(spoken)} [{line_profile}]')
            y = model.generate(line, language_id=lang, exaggeration=line_ex, cfg_weight=line_cfg, temperature=line_temp).detach().cpu().numpy().reshape(-1)
            y = y * (0.98 / max(0.98, float(np.max(np.abs(y)))))
            if pieces:
                gap = 0.25 if pending_pause is None else pending_pause
                if gap > 0:
                    pieces.append(np.zeros(int(model.sr * gap), dtype=np.float32))
            pending_pause = None
            pieces.append(y)
            if save_parts and len(spoken) > 1:
                save_audio(run / f'{stem}_part-{part_idx:03}.{ext}', y, model.sr, out_format, normalize)
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    save_audio(target, np.concatenate(pieces), model.sr, out_format, normalize)
    size_kb = target.stat().st_size / 1024
    size_str = f'{size_kb/1024:.2f} MB' if size_kb >= 1024 else f'{size_kb:.0f} KB'
    norm_tag = ' | loudnorm' if normalize else ''
    return str(target), f'{time.perf_counter()-start:.1f} s | {size_str} ({out_format}){norm_tag} | Peak PyTorch allocation: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | {target}'


def convert_voice(src_audio, tgt_audio, out_name, out_format, normalize):
    if not src_audio or not tgt_audio:
        raise gr.Error('Select both a source audio file and a target voice reference.')
    ext, _ = OUTPUT_FORMATS.get(out_format, ('wav', None))
    if (ext != 'wav' or normalize) and not find_ffmpeg():
        raise gr.Error(f'Cannot use {out_format} / loudness normalization: ffmpeg was not found.')
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    src_path, src_tmp = prepare_audio(src_audio)
    tgt_path, tgt_tmp = prepare_audio(tgt_audio)
    try:
        print('VC converting:', Path(src_audio).name, '->', Path(tgt_audio).name)
        y = vc_model.generate(src_path, target_voice_path=tgt_path).detach().cpu().numpy().reshape(-1)
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f'{type(e).__name__}: {e}')
    finally:
        if src_tmp is not None:
            src_tmp.unlink(missing_ok=True)
        if tgt_tmp is not None:
            tgt_tmp.unlink(missing_ok=True)
    y = y * (0.98 / max(0.98, float(np.max(np.abs(y)))))
    today = datetime.now()
    run = out / f'{today.day:02}_{MONTHS[today.month-1]}_{today.year} _ VC'
    run.mkdir(parents=True, exist_ok=True)
    src_stem = safe_name(out_name or Path(src_audio).stem, 'Converted', 48)
    tgt_stem = safe_name(Path(tgt_audio).stem, 'Target', 32)
    base = f'{src_stem}_to_{tgt_stem}'
    index = 1
    while True:
        stem = base if index == 1 else f'{base}_{index:02}'
        target = run / f'{stem}.{ext}'
        if not target.exists():
            break
        index += 1
    save_audio(target, y, vc_model.sr, out_format, normalize)
    settings = dict(
        mode='vc', source=Path(src_audio).name, target_voice=Path(tgt_audio).name,
        output_format=out_format, normalize_loudness=bool(normalize)
    )
    (run / f'{stem}.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf8')
    size_kb = target.stat().st_size / 1024
    size_str = f'{size_kb/1024:.2f} MB' if size_kb >= 1024 else f'{size_kb:.0f} KB'
    norm_tag = ' | loudnorm' if normalize else ''
    return str(target), f'VC | {time.perf_counter()-start:.1f} s | {size_str} ({out_format}){norm_tag} | Peak PyTorch allocation: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | {target}', str(target)


CSS = build_font_css() + r'''
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;
  padding: clamp(12px, 2.2vw, 32px) !important; box-sizing: border-box;}
#mast-row {display:flex !important; align-items:center !important; justify-content:space-between; gap:12px; padding:0 0 8px; flex-wrap:nowrap;}
#mast-row #mast {flex:1 1 auto; min-width:0;}
#mast .brand {display:flex; align-items:center; gap:14px; padding:0;}
#mast svg {width:44px; height:44px; flex:none; border-radius:14px; background:#122f33; color:#62ead5;}
#mast h1 {font:700 clamp(21px, 2.5vw, 28px)/1.2 'Segoe UI',sans-serif; letter-spacing:-.7px; margin:0; color:var(--body-text-color);}
#mast small {font:500 13px/1.6 'Segoe UI',sans-serif; color:var(--body-text-color-subdued);}
#mast-actions {display:flex !important; align-items:center !important; justify-content:flex-end; gap:10px; flex:0 0 auto !important; width:auto !important; min-width:0 !important;}
#mast-actions .badge {padding:6px 13px; border-radius:24px; background:#113732; color:#7bf1d7; font:600 12px/1.5 'Segoe UI',sans-serif; white-space:nowrap;}
#restart-btn {width:auto !important; min-width:0 !important; flex:0 0 auto !important; padding:6px 14px !important; min-height:32px !important; height:32px !important; border-radius:24px !important; background:#182630 !important; border:1px solid #39bea6 !important; color:#87ffe4 !important; font:600 12.5px/1 'Segoe UI',sans-serif !important; white-space:nowrap; box-shadow:none !important; transition:background .15s, border-color .15s;}
#restart-btn:hover {background:#113732 !important; border-color:#62ead5 !important;}
#workspace, #vc-workspace {display:grid !important; grid-template-columns:minmax(340px, 4fr) minmax(0, 7fr); gap:20px; align-items:start;}
#workspace .panel, #vc-workspace .panel {min-width:0 !important; gap:14px; padding:clamp(14px,1.6vw,22px); background:var(--block-background-fill); border:1px solid var(--block-border-color); border-radius:18px; box-sizing:border-box; overflow:visible !important;}
#workspace h2, #vc-workspace h2 {font-size:18px; letter-spacing:-.3px; margin:0;}
#workspace h2 span, #vc-workspace h2 span {display:inline-block; margin-right:10px; color:var(--color-accent); font:600 13px/1.5 monospace;}
#workspace .form, #vc-workspace .form {min-width:0 !important;}
#fields {display:grid !important; grid-template-columns:minmax(0, 3fr) minmax(0, 2fr); gap:12px; align-items:stretch !important;}
#fields > .param-card {height:100% !important;}
.param-card {background:var(--block-background-fill); border:1px solid var(--block-border-color); border-radius:12px; padding:10px 12px 10px !important; gap:6px !important; overflow:visible !important; box-sizing:border-box;}
.param-card > div, .param-card .block {border:none !important; background:transparent !important; box-shadow:none !important; padding:0 !important; overflow:visible !important;}
.output-card {background:var(--block-background-fill); border:1px solid var(--block-border-color); border-radius:12px; padding:12px !important; gap:10px !important; box-sizing:border-box;}
.output-card > .form, .output-card .block {border:none !important; background:transparent !important; box-shadow:none !important; padding:0 !important;}
.output-card label:has(input[type="checkbox"]) {padding:4px 0 !important;}
#profiles .wrap {display:grid !important; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:6px;}
#profiles label:has(input[type=radio]) {border-radius:9px; padding:9px; font-weight:600;}
#profiles label:has(input:checked) {background:#113732; border-color:#39bea6;}
#profiles label:has(input:checked) span {color:#87ffe4 !important;}
#profiles label:has(input:disabled) {opacity:.62; cursor:not-allowed;}
.profile-lock-note {margin-top:-6px; padding:8px 12px; border-radius:8px; background:rgba(250,204,21,.1); border-right:3px solid #facc15; font:400 13.5px/1.9 'YekanBakh','Segoe UI',Tahoma,sans-serif; text-align:right; color:#fef3c7;}
.profile-lock-note code {background:rgba(255,255,255,.1); color:#fde68a; padding:1px 5px; border-radius:4px; font-family:Consolas,monospace; font-size:12.5px; direction:ltr; unicode-bidi:embed;}
#script textarea {font: 16px/1.65 'Segoe UI',sans-serif !important; padding:14px; height:clamp(185px,26vh,330px) !important; overflow-y:auto !important; resize:vertical; unicode-bidi:plaintext;}
#render, #vc-render {border:none; border-radius:11px; min-height:48px; background:#5de3c5; color:#072521; font-size:16px; font-weight:700;}
#render:hover, #vc-render:hover {background:#85f7db;}
#details textarea {font:13px/1.55 Consolas,monospace; overflow-wrap:anywhere;}
.param-head {display:flex; align-items:center; justify-content:space-between; gap:8px; margin:0; padding:0; position:relative;}
.param-pill {display:inline-flex; align-items:center; padding:3px 9px; border-radius:6px; background:#14866d; color:#f0fffa; font:600 12.5px/1.4 'Segoe UI',sans-serif; letter-spacing:.1px;}
.hint-wrap {position:relative; display:inline-flex; align-items:center; cursor:help; outline:none;}
.hint-icon {display:inline-flex; align-items:center; justify-content:center; width:20px; height:20px; border-radius:50%; background:#173d38; border:1px solid #39bea6; color:#87ffe4; font:700 13px/1 'YekanBakh','Segoe UI',Tahoma,sans-serif; transition:background .15s;}
.hint-wrap:hover .hint-icon, .hint-wrap:focus .hint-icon {background:#245d54;}
.hint-pop {display:none; position:absolute; left:28px; top:50%; transform:translateY(-50%); width:min(380px, 82vw); padding:13px 15px; border-radius:11px; background:#0f1f24; border:1px solid #39bea6; box-shadow:0 10px 28px rgba(0,0,0,.48); color:#eefaf8; font:400 14.5px/2.05 'YekanBakh','Segoe UI',Tahoma,sans-serif; text-align:right; z-index:999; pointer-events:none;}
.hint-wrap:hover .hint-pop, .hint-wrap:focus .hint-pop {display:block;}
.script-stats {margin-top:-4px; padding:11px 14px; border-radius:10px; background:rgba(17,55,50,.38); border:1px solid var(--block-border-color); font:400 14px/2 'YekanBakh','Segoe UI',Tahoma,sans-serif; color:var(--body-text-color);}
.script-stats .stat-row {display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center;}
.script-stats .stat-ok b {color:#62ead5;}
.script-stats .stat-warn b {color:#facc15;}
.script-stats .stat-err b {color:#f87171;}
.script-stats .stat-hint {margin-top:6px; font-size:13.5px; line-height:1.95; color:var(--body-text-color-subdued);}
.script-stats code {background:rgba(255,255,255,.1); padding:1px 6px; border-radius:4px; font-family:Consolas,monospace; font-size:13px; direction:ltr; unicode-bidi:embed;}
#tag-guide > button, #tag-guide .label-wrap {overflow:hidden !important;}
#tag-guide .label-wrap {direction:rtl; text-align:right; min-height:42px; align-items:center !important; font-family:'YekanBakh','Segoe UI',Tahoma,sans-serif !important;}
#tag-guide .label-wrap span {font-family:'YekanBakh','Segoe UI',Tahoma,sans-serif !important; font-size:15px !important; line-height:1.5 !important; font-weight:700; text-align:right; flex:1; overflow:visible !important;}
#style-bank .bank-hint, #tag-guide .tag-scope-note, .vc-hint {padding:10px 13px; margin-bottom:8px; border-radius:8px; background:rgba(98,234,213,.1); border-right:3px solid #39bea6; font:400 13.5px/1.95 'YekanBakh','Segoe UI',Tahoma,sans-serif; text-align:right; color:var(--body-text-color);}
#style-bank .bank-hint code, #tag-guide .tag-scope-note code, .vc-hint code {background:rgba(98,234,213,.16); color:#87ffe4; padding:1px 6px; border-radius:4px; font-family:Consolas,monospace; font-size:12.5px; direction:ltr; unicode-bidi:embed;}
#chatter-restart-overlay {position:fixed; inset:0; z-index:99999; display:flex; align-items:center; justify-content:center; background:rgba(7,15,20,.82); backdrop-filter:blur(6px);}
#chatter-restart-overlay .restart-card {display:flex; flex-direction:column; align-items:center; gap:14px; padding:28px 34px; border-radius:16px; background:#0f1f24; border:1px solid #39bea6; box-shadow:0 18px 48px rgba(0,0,0,.55); max-width:min(420px, 88vw); text-align:center; font-family:'YekanBakh','Segoe UI',Tahoma,sans-serif;}
#chatter-restart-overlay .restart-spinner {width:42px; height:42px; border-radius:50%; border:4px solid rgba(98,234,213,.22); border-top-color:#62ead5; animation:chatterSpin .85s linear infinite;}
#chatter-restart-overlay .restart-title {font-size:18px; font-weight:700; color:#eefaf8;}
#chatter-restart-overlay .restart-sub {font-size:14px; line-height:1.9; color:#b8d4cf;}
@keyframes chatterSpin {to {transform:rotate(360deg);}}
#tag-guide .tag-row {display:flex; align-items:center; justify-content:space-between; gap:12px; padding:6px 0; border-bottom:1px solid rgba(255,255,255,.07);}
#tag-guide .tag-desc {font:400 14.5px/1.95 'YekanBakh','Segoe UI',Tahoma,sans-serif; text-align:right; color:var(--body-text-color);}
#tag-guide .tag-desc code {background:rgba(98,234,213,.14); color:#87ffe4; padding:1px 6px; border-radius:4px; font-family:Consolas,monospace; font-size:13px; direction:ltr; unicode-bidi:embed;}
.fa-btn button, #open-out-btn, #vc-open-out-btn {font-family:'YekanBakh','Segoe UI',Tahoma,sans-serif !important; font-size:14.5px !important; direction:rtl;}
@media(max-width: 880px){#workspace, #vc-workspace {grid-template-columns:minmax(0,1fr); gap:14px;} #fields {grid-template-columns:minmax(0,1fr);} #mast-actions .badge {display:none;} .hint-pop {left:auto; right:0; top:26px; transform:none;}}
@media(max-width: 480px){#workspace .panel {padding:10px;gap:10px;} #mast .brand {gap:9px;} #mast small{font-size:12px;}}
'''

with gr.Blocks(title='ChatterLocal | Narration Studio') as ui:
    with gr.Row(elem_id='mast-row'):
        gr.HTML('''<div class="brand">
            <svg viewBox="0 0 44 44" aria-hidden="true"><path d="M10 20v4m6-10v16m6-22v28m6-20v12m6-9v6" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>
            <div><h1>Narration Studio</h1><small>Chatterbox Multilingual V3</small></div></div>''', elem_id='mast')
        with gr.Row(elem_id='mast-actions'):
            restart_btn = gr.Button('↻  Restart', size='sm', elem_id='restart-btn', scale=0, min_width=95)
            gr.HTML('<div class="badge">● &nbsp; Local GPU &nbsp; / &nbsp; CUDA</div>')
    with gr.Tabs():
        with gr.Tab('Narration Studio (TTS)'):
            with gr.Row(elem_id='workspace'):
                with gr.Column(min_width=0, elem_classes=['panel']):
                    gr.HTML('<h2><span>01</span>Voice &amp; settings</h2>')
                    audio = gr.Audio(value=str(ref) if ref.exists() else None, type='filepath', label='Reference voice', sources=['upload','microphone'])
                    with gr.Accordion('Saved reference samples (Style Bank)', open=False, elem_id='style-bank'):
                        gr.HTML(
                            '<div class="bank-hint" dir="rtl">'
                            'این بخش برای <b>ذخیره و انتخاب سریع چند فایل صوتی مرجع (Sample)</b> است (مثلاً صدای آرام، هیجانی یا گوینده‌های مختلف).<br>'
                            'فایل صوتی را بالا آپلود کنید، یک نام بنویسید (مثل <code>Ali-Calm</code>) و <code>Save</code> را بزنید تا با فرمت <code>WAV</code> در پوشه <code>voices/</code> ذخیره شود؛ دفعات بعد فقط از منوی زیر انتخابش کنید.'
                            '</div>'
                        )
                        with gr.Row():
                            saved_voice = gr.Dropdown(choices=list_saved_voices(), value=None, label='Select saved sample', scale=3, min_width=140)
                            refresh_voices_btn = gr.Button('Refresh', scale=1, min_width=70)
                        with gr.Row():
                            save_voice_name = gr.Textbox(label='Save current as', placeholder='e.g. Ali-Calm', scale=3, min_width=120)
                            save_voice_btn = gr.Button('Save', scale=1, min_width=65)
                        delete_voice_btn = gr.Button('Delete selected', size='sm')
                        voice_bank_status = gr.Markdown('')
                    speaker = gr.Textbox(label='Speaker ID (optional, for filenames)', placeholder='e.g. Ali-01')
                    sample_name = gr.Textbox(label='Sample Name (optional, without extension)', placeholder='Blank = reference filename')
                    initial = PROFILES[DEFAULT]
                    with gr.Row(elem_id='fields'):
                        with gr.Column(min_width=140, scale=3, elem_classes=['param-card']):
                            gr.HTML(param_header('Output language'))
                            lang = gr.Dropdown(choices=[(f'{name} ({code})', code) for code, name in SUPPORTED_LANGUAGES.items()], value='en', show_label=False)
                        with gr.Column(min_width=100, scale=2, elem_classes=['param-card']):
                            gr.HTML(param_header('Seed', SEED_HINT))
                            seed = gr.Number(value=initial[3], precision=0, minimum=0, maximum=2147483647, show_label=False)
                    with gr.Column(elem_classes=['param-card']):
                        gr.HTML(param_header('Exaggeration', EX_HINT))
                        ex = gr.Slider(0.25, 1.5, value=initial[0], step=0.05, show_label=False)
                    with gr.Column(elem_classes=['param-card']):
                        gr.HTML(param_header('CFG / Pace', CFG_HINT))
                        cfg = gr.Slider(0, 1, value=initial[1], step=0.05, show_label=False)
                    with gr.Column(elem_classes=['param-card']):
                        gr.HTML(param_header('Temperature', TEMP_HINT))
                        temp = gr.Slider(0.1, 1.2, value=initial[2], step=0.05, show_label=False)
                    with gr.Column(elem_classes=['output-card']):
                        out_format = gr.Dropdown(choices=list(OUTPUT_FORMATS.keys()), value=DEFAULT_FORMAT, label='Output format & bitrate')
                        normalize = gr.Checkbox(value=False, label='Normalize loudness (ffmpeg loudnorm, -16 LUFS)')
                        save_parts = gr.Checkbox(value=False, label='Also save separate part files')
                with gr.Column(min_width=0, elem_classes=['panel']):
                    gr.HTML('<h2><span>02</span>Script</h2>')
                    text = gr.Textbox(label='One passage per line (≤300 chars)', value=sample, lines=7, max_lines=14, elem_id='script')
                    stats_box = gr.HTML(script_stats(sample))
                    with gr.Accordion('راهنمای تگ‌ها (برای درج در محل مکان‌نما کلیک کنید)', open=False, elem_id='tag-guide'):
                        gr.HTML(
                            '<div class="tag-scope-note" dir="rtl">'
                            'هر تگ از همان نقطه‌ای که قرار می‌گیرد روی متن بعدی اعمال می‌شود تا وقتی که تگ دیگری (مثلاً <code>[Balanced]</code>) بگذارید. '
                            'اگر می‌خواهید فقط یک جمله <code>[Calm]</code> باشد، بعد از آن دوباره <code>[Balanced]</code> را بگذارید. '
                            'تگ‌ها هم در اول خط و هم وسط متن کار می‌کنند.'
                            '</div>'
                        )
                        tag_buttons = []
                        for tag_name, desc in TAG_HELP:
                            with gr.Row(elem_classes=['tag-row']):
                                btn = gr.Button(tag_name, size='sm', scale=0, min_width=130)
                                gr.HTML(f'<div class="tag-desc" dir="rtl"><code>{tag_name}</code> — {desc}</div>')
                                tag_buttons.append((btn, tag_name))
                    profile = gr.Radio([*PROFILES, 'Custom'], value=DEFAULT, label='Voice profile · Presets reset seed to 42', elem_id='profiles')
                    profile_lock_note = gr.HTML('')
                    button = gr.Button('Generate & save audio', variant='primary', elem_id='render')
                    batch_button = gr.Button('Generate & save ALL 8 presets (A–H)')
                    gr.HTML('<h2><span>03</span>Latest render</h2>')
                    result = gr.Audio(label='Narration', interactive=False)
                    status = gr.Textbox(label='Render details & file path', placeholder='Audio files are saved in the outputs folder.', lines=2, max_lines=4, interactive=False, elem_id='details')
                    open_out_btn = gr.Button('باز کردن محل فایل خروجی', size='sm', elem_id='open-out-btn')
                    last_output_path = gr.State(None)
        with gr.Tab('Voice Conversion (VC)'):
            with gr.Row(elem_id='vc-workspace'):
                with gr.Column(min_width=0, elem_classes=['panel']):
                    gr.HTML('<h2><span>01</span>Input &amp; target voice</h2>')
                    gr.HTML(
                        '<div class="vc-hint" dir="rtl">'
                        'این تب از مدل داخلی <code>ChatterboxVC</code> (با همان <code>s3gen</code> بارگذاری‌شده و <b>بدون نیاز به VRAM اضافه</b>) استفاده می‌کند.<br>'
                        '<b>کاربرد:</b> لحن، مکث‌ها و احساس <b>صدای ورودی</b> را حفظ می‌کند و فقط <b>رنگ صدا</b> را به صدای هدف تبدیل می‌کند. (لهجه یا تلفظ را تغییر نمی‌دهد و حذف نویز انجام نمی‌دهد.)'
                        '</div>'
                    )
                    vc_source = gr.Audio(type='filepath', label='Source audio (صدای ورودی که لحنش حفظ می‌شود)', sources=['upload', 'microphone'])
                    vc_target = gr.Audio(type='filepath', label='Target voice (صدای هدف که رنگ صدایش اعمال می‌شود)', sources=['upload', 'microphone'])
                    with gr.Row():
                        vc_saved_target = gr.Dropdown(choices=list_saved_voices(), value=None, label='Quick pick target from Style Bank', scale=3, min_width=140)
                        vc_refresh_btn = gr.Button('Refresh', scale=1, min_width=70)
                with gr.Column(min_width=0, elem_classes=['panel']):
                    gr.HTML('<h2><span>02</span>Output &amp; convert</h2>')
                    vc_out_name = gr.Textbox(label='Output name (optional, without extension)', placeholder='Blank = source filename')
                    with gr.Column(elem_classes=['output-card']):
                        vc_format = gr.Dropdown(choices=list(OUTPUT_FORMATS.keys()), value=DEFAULT_FORMAT, label='Output format & bitrate')
                        vc_normalize = gr.Checkbox(value=False, label='Normalize loudness (ffmpeg loudnorm, -16 LUFS)')
                    vc_button = gr.Button('Convert voice', variant='primary', elem_id='vc-render')
                    gr.HTML('<h2><span>03</span>Converted result</h2>')
                    vc_result = gr.Audio(label='Converted narration', interactive=False)
                    vc_status = gr.Textbox(label='Conversion details & file path', placeholder='Converted files are saved in the outputs folder.', lines=2, max_lines=4, interactive=False, elem_id='details')
                    vc_open_out_btn = gr.Button('باز کردن محل فایل خروجی', size='sm', elem_id='vc-open-out-btn')
                    vc_last_output_path = gr.State(None)
    text.change(on_script_change, [text, profile], [stats_box, profile, profile_lock_note], queue=False, show_progress='hidden')
    for _btn, _tag in tag_buttons:
        _btn.click(None, [text], [text], js=make_insert_js(_tag), queue=False, show_progress='hidden')
    open_out_btn.click(open_output_location, last_output_path, None, queue=False, show_progress='hidden')
    restart_btn.click(restart_app, None, status, js=RESTART_OVERLAY_JS, queue=False, show_progress='hidden')
    saved_voice.input(load_saved_voice, saved_voice, audio, queue=False, show_progress='hidden')
    refresh_voices_btn.click(lambda: gr.update(choices=list_saved_voices()), None, saved_voice, queue=False, show_progress='hidden')
    save_voice_btn.click(save_voice_sample, [audio, save_voice_name], [saved_voice, voice_bank_status], queue=False)
    delete_voice_btn.click(delete_saved_voice, saved_voice, [saved_voice, voice_bank_status], queue=False)
    controls = [ex, cfg, temp, seed]
    profile.input(apply_profile, profile, controls, queue=False, show_progress='hidden', trigger_mode='always_last')
    for field in controls:
        field.input(lambda: 'Custom', None, profile, queue=False, show_progress='hidden')
    inputs = [audio, text, lang, speaker, sample_name, out_format, normalize, save_parts, profile, *controls]
    for action, is_batch in [(button, False), (batch_button, True)]:
        action.click(render, [*inputs, gr.State(is_batch)], [result, status, last_output_path], concurrency_id='gpu', concurrency_limit=1)
    vc_saved_target.input(load_saved_voice, vc_saved_target, vc_target, queue=False, show_progress='hidden')
    vc_refresh_btn.click(lambda: gr.update(choices=list_saved_voices()), None, vc_saved_target, queue=False, show_progress='hidden')
    vc_open_out_btn.click(open_output_location, vc_last_output_path, None, queue=False, show_progress='hidden')
    vc_button.click(convert_voice, [vc_source, vc_target, vc_out_name, vc_format, vc_normalize], [vc_result, vc_status, vc_last_output_path], concurrency_id='gpu', concurrency_limit=1)
ui.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=os.environ.get('CHATTER_RESTART') != '1', show_error=True,
          css=CSS, theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate', font=['Segoe UI', 'Arial', 'sans-serif'], font_mono=['Consolas', 'monospace']), footer_links=[])
