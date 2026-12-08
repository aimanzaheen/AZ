#!/usr/bin/env python3
"""Build "The 12 Days of Grant Season": synthesized music + sung vocals + karaoke video.

Melody: traditional "Twelve Days of Christmas" (Frederic Austin, 1909; public domain), key of F.
Needs: numpy, Pillow, ffmpeg, espeak-ng.
Usage: python3 make_song.py  -> writes grant_season_song.mp4 (+ .wav) next to this script.
"""
import os, re, subprocess, tempfile, wave, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
EIGHTH = 0.30            # seconds per eighth note (quarter = 100 bpm)
FPS = 24
W, H = 1280, 720

# ----------------------------------------------------------------------------- song spec
PITCH = {'C': 60, 'D': 62, 'E': 64, 'F': 65, 'G': 67, 'A': 69, 'B': 70, 'Bn': 71, 'c': 72, 'd': 74}

ORDINALS = ["first", "sec-ond", "third", "fourth", "fifth", "sixth",
            "sev-enth", "eighth", "ninth", "tenth", "e-lev-enth", "twelfth"]

# (text, notes before verse 5 / standard, notes from verse 5 on (descending figure) or None)
ITEMS = {
    12: ("Twelve mice a_run-ning", "c2 G1 A1 B1 B1", None),
    11: ("E-lev-en re-sub-mis-sions", "c.5 c1 c.5 G.5 G.5 A1 B2", None),
    10: ("Ten lab mates a_stress-ing", "c1 c1 G1 A1 B1 B1", None),
    9:  ("Nine hours of scor-ing", "c2 G1 A1 B1 B1", None),
    8:  ("Eight days of im-a-ging", "c2 G1 A1 B1 B.5 B.5", None),
    7:  ("Sev-en grand gone miss-ing", "c1 c1 G1 A1 B1 B1", None),
    6:  ("Six (H-B-I Core) room book-ings", "c1 c.5 c.5 G.5 G.5 A1 B1 B1", None),
    5:  ("Five cry-ing train-ees!", "c4 d1 Bn3 c2 c6", None),
    4:  ("Four “ur-gent” meet-ings", "c2 G1 A1 B1 B1", "c1 B1 A1 G1 F2"),
    3:  ("Three harsh re-views", "c2 G1 A1 B2", "B2 D1.5 D.5 F2"),
    2:  ("Two ed-it-ed aims", "c2 G1 A1 B1 B1", "G1 F1 E1 D1 C2"),
}
FINAL_V1 = ("A fi-nal grant due at three!", "B1 c2 d1+B1 A1 F1 G2 F6")
FINAL = ("And a fi-nal grant due at three!", "A1 B1 c2 d1+B1 A1 F1 G2 F6")

EMOJI = {1: "⏰", 2: "\U0001F4DD", 3: "\U0001F44E", 4: "\U0001F6A8", 5: "\U0001F62D",
         6: "\U0001F4C5", 7: "\U0001F4B8", 8: "\U0001F52C", 9: "\U0001F4CA", 10: "\U0001F62B",
         11: "\U0001F501", 12: "\U0001F42D"}

# How each sung syllable is pronounced (keys: lowercase, letters only)
SAY = {"the": "thuh", "of": "uv", "to": "too", "a": "uh", "sea": "see", "son": "sun",
       "p": "pee", "i": "eye", "fi": "fie", "nal": "nul", "sec": "seck", "ond": "und",
       "sev": "sev", "enth": "enth", "e": "ih", "lev": "lev", "en": "un", "re": "ree",
       "sub": "sub", "mis": "mish", "sions": "uns", "stress": "stress", "ing": "ing",
       "scor": "score", "im": "im", "ging": "jing", "h": "aitch", "b": "bee",
       "ings": "ings", "ees": "ee", "ur": "er", "gent": "jent", "views": "views",
       "ed": "ed", "it": "it", "run": "run", "ning": "ning", "hours": "hours",
       "eighth": "eighth", "fifth": "fifth", "sixth": "sixth", "twelfth": "twelfth",
       "core": "core", "book": "book", "aims": "aims", "harsh": "harsh"}


def parse_notes(spec):
    out = []
    for tok in spec.split():
        parts = []
        for p in tok.split('+'):
            m = re.match(r"(Bn|[A-Gcd])([\d.]+)$", p)
            parts.append((PITCH[m.group(1)], float(m.group(2))))
        out.append(parts)
    return out


def tokenize(text):
    """Return list of (display_syllable, space_after)."""
    toks = []
    for word in text.split(' '):
        # '-' splits syllables; '_' splits syllables and shows a hyphen
        parts = re.split(r"([-_])", word)
        syls = parts[0::2]
        seps = parts[1::2] + [""]
        for i, s in enumerate(syls):
            toks.append((s + ("-" if seps[i] == "_" else ""), i == len(syls) - 1))
    return toks


def say_of(s):
    k = re.sub(r"[^a-z]", "", s.lower())
    return SAY.get(k, k)


class Song:
    def __init__(self):
        self.notes = []     # (t, dur, midi, say or None, vocal bool)
        self.verses = []    # list of dict(day, start, end, lines=[{syls:[(text,space,t)], emoji_day}])
        self.t = 0.0

    def phrase(self, text, notes, line, vocal=True):
        toks = tokenize(text)
        nl = parse_notes(notes)
        assert len(toks) == len(nl), (text, len(toks), len(nl))
        for (disp, sp), parts in zip(toks, nl):
            line["syls"].append((disp, sp, self.t))
            total = sum(d for _, d in parts) * EIGHTH
            first = True
            for midi, d in parts:
                self.notes.append(dict(t=self.t, dur=d * EIGHTH, midi=midi,
                                       say=say_of(disp) if (vocal and first) else None,
                                       sdur=total, vocal=vocal))
                first = False
                self.t += d * EIGHTH


def build_song():
    s = Song()
    # instrumental intro: the "final grant due at three" phrase
    dummy = {"syls": []}
    s.phrase(*FINAL, dummy, vocal=False)
    intro_end = s.t
    for day in range(1, 13):
        v = dict(day=day, start=s.t, lines=[])
        ordw = ORDINALS[day - 1]
        n_ord = len(ordw.split('-'))
        head = {"syls": [], "emoji": None, "kind": "head"}
        pick = {1: "C1 C1 C2 F1 F1", 2: "C1 C1 C1 F1 F1 F1", 3: "C1 C1 C1 F.5 F.5 F1 F1"}[n_ord]
        s.phrase(f"On the {ordw} day of", pick, head)
        s.phrase("grant sea-son, my P.-I. sent to me:",
                 "F2 E.5 E.5 F1 G1 A1 B1 G1 " + ("A3" if day == 1 else "A4"), head)
        v["lines"].append(head)
        for k in range(day, 1, -1):
            text, std, desc = ITEMS[k]
            notes = desc if (desc and day >= 5) else std
            ln = {"syls": [], "emoji": k, "kind": "item"}
            s.phrase(text, notes, ln)
            v["lines"].append(ln)
        ln = {"syls": [], "emoji": 1, "kind": "item"}
        s.phrase(*(FINAL_V1 if day == 1 else FINAL), ln)
        v["lines"].append(ln)
        v["end"] = s.t
        s.verses.append(v)
    # let the final note ring a little longer
    s.notes[-1]["dur"] += 4 * EIGHTH
    s.notes[-1]["sdur"] += 4 * EIGHTH
    s.song_end = s.t + 4 * EIGHTH
    s.intro_end = intro_end
    return s


# ----------------------------------------------------------------------------- synthesis helpers
def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(buf, start, sig):
    i = int(start * SR)
    if i >= len(buf):
        return
    n = min(len(sig), len(buf) - i)
    buf[i:i + n] += sig[:n]


def pluck(f, dur, bright=1.0, decay=2.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for h, a in [(1, 1.0), (2, 0.45 * bright), (3, 0.22 * bright), (4, 0.12 * bright), (5, 0.06 * bright)]:
        if f * h < SR / 2:
            sig += a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * decay * (1 + 0.35 * (h - 1)))
    att = np.minimum(1, t / 0.004)
    rel = np.minimum(1, (n - np.arange(n)) / (0.03 * SR))
    return sig * att * rel


def celesta(f, dur):
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    sig = (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 8)) * np.exp(-t * 2.2)
    sig *= np.minimum(1, t / 0.003)
    sig *= np.minimum(1, (n - np.arange(n)) / (0.05 * SR))
    return sig


def pad(freqs, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for f in freqs:
        sig += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t + 0.5)
    env = np.minimum(1, t / 0.12) * np.minimum(1, (n - np.arange(n)) / (0.12 * SR))
    return sig * env / max(1, len(freqs))


CHORDS = {
    "F": (5, [5, 9, 0]), "Bb": (10, [10, 2, 5]), "C7": (0, [0, 4, 7, 10]),
    "Gm": (7, [7, 10, 2]), "Dm": (2, [2, 5, 9]), "G7": (7, [7, 11, 2, 5]),
}


def choose_chords(song, total):
    win = 4 * EIGHTH
    nwin = int(math.ceil(total / win))
    mel = [n for n in song.notes]
    res, prev = [], "F"
    for w in range(nwin):
        a, b = w * win, (w + 1) * win
        best, bs = prev, -1e9
        for name, (root, pcs) in CHORDS.items():
            sc = 0.0
            for n in mel:
                o = min(b, n["t"] + n["dur"]) - max(a, n["t"])
                if o <= 0:
                    continue
                wgt = o * (1.6 if abs(n["t"] - a) < 1e-6 else 1.0)
                sc += wgt if n["midi"] % 12 in pcs else -0.6 * wgt
            sc += 0.15 if name == prev else 0
            sc += {"F": 0.1, "Bb": 0.05, "C7": 0.05}.get(name, -0.05)
            if sc > bs:
                best, bs = name, sc
        res.append(best)
        prev = best
    return res, win


def sleigh(n_len):
    n = int(n_len * SR)
    noise = np.random.randn(n)
    noise = np.diff(np.diff(noise, prepend=0), prepend=0)
    t = np.arange(n) / SR
    return noise * np.exp(-t * 45) * 0.25


# ----------------------------------------------------------------------------- vocals (espeak + PSOLA)
VOICE_DIR = "/usr/lib/x86_64-linux-gnu/espeak-ng-data/voices/!v"


def ensure_voice():
    path = os.path.join(VOICE_DIR, "grantsinger")
    with open(path, "w") as f:
        f.write("language variant\nname grantsinger\ngender female\npitch 230 230\nflutter 0\n"
                "intonation 0\nbreath 0\n")
    return "en-us+grantsinger"


def read_wav(path):
    w = wave.open(path)
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
    return x, sr


def est_f0(x, sr):
    seg = x
    if len(seg) > 4096:
        c = np.argmax(np.convolve(np.abs(x), np.ones(1024), 'same'))
        seg = x[max(0, c - 2048):c + 2048]
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, 'full')[len(seg) - 1:]
    lo, hi = int(sr / 400), int(sr / 120)
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / lag


_cache = {}


def syllable_audio(voice, text, tmp):
    if text in _cache:
        return _cache[text]
    p = os.path.join(tmp, "s.wav")
    subprocess.run(["espeak-ng", "-v", voice, "-s", "175", "-g", "0", "-w", p, text], check=True)
    x, sr = read_wav(p)
    env = np.convolve(np.abs(x), np.ones(64) / 64, 'same')
    idx = np.where(env > 0.02 * env.max())[0]
    x = x[max(0, idx[0] - 30): idx[-1] + 30]
    # resample to SR
    n_out = int(len(x) * SR / sr)
    x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
    f0 = est_f0(x, SR)
    _cache[text] = (x, f0)
    return x, f0


def psola(x, f0_in, f0_out, out_len, keep_attack=0.07, keep_release=0.04):
    P_in = SR / f0_in
    P_out = SR / f0_out
    L = len(x)
    out = np.zeros(out_len + int(2 * P_in) + 2)
    wsum = np.zeros_like(out)
    phase = int(np.argmax(x)) % int(P_in)
    a = min(keep_attack * SR, 0.4 * L)
    r = min(keep_release * SR, 0.2 * L)
    half = int(P_in)
    win = np.hanning(2 * half + 1)
    xp = np.concatenate([np.zeros(half + 1), x, np.zeros(half + 1)])

    def warp(t):
        if out_len > a + r + 10:
            if t < a:
                return t
            if t > out_len - r:
                return L - (out_len - t)
            return a + (t - a) * (L - a - r) / (out_len - a - r)
        return t * L / out_len

    j = 0
    while True:
        t = j * P_out
        if t >= out_len:
            break
        ti = warp(t)
        k = round((ti - phase) / P_in)
        c = int(round(phase + k * P_in))
        c = min(max(c, 0), L - 1)
        g = xp[c + 1: c + 1 + 2 * half + 1] * win
        o = int(round(t))
        out[o:o + len(g)] += g
        wsum[o:o + len(g)] += win
        j += 1
    out = out[half:half + out_len]
    ws = wsum[half:half + out_len]
    out = out / np.maximum(ws, 0.5) * 0.8
    fade = int(0.025 * SR)
    if len(out) > 2 * fade:
        out[-fade:] *= np.linspace(1, 0, fade)
        out[:64] *= np.linspace(0, 1, 64)
    return out


def render_vocals(song, total):
    voice = ensure_voice()
    buf = np.zeros(int(total * SR) + SR)
    with tempfile.TemporaryDirectory() as tmp:
        # pre-collect pitch glides for melismas: build per-syllable list of (midi, dur)
        notes = song.notes
        i = 0
        while i < len(notes):
            n = notes[i]
            if not n["vocal"] or n["say"] is None:
                i += 1
                continue
            parts = [n]
            j = i + 1
            while j < len(notes) and notes[j]["vocal"] and notes[j]["say"] is None:
                parts.append(notes[j]); j += 1
            x, f0 = syllable_audio(voice, n["say"], tmp)
            sung_len = sum(p["dur"] for p in parts)
            gap = 0.03 if sung_len > 0.25 else 0.012
            out_len = int((sung_len - gap) * SR)
            if len(parts) == 1:
                y = psola(x, f0, mtof(n["midi"]), out_len)
            else:
                # melisma: render whole syllable, then re-pitch piecewise
                y = np.zeros(out_len)
                base = psola(x, f0, f0, out_len)
                pos = 0
                for p in parts:
                    seg_len = min(int(p["dur"] * SR), out_len - pos)
                    if seg_len <= 0:
                        break
                    seg = base[pos:pos + seg_len]
                    y[pos:pos + seg_len] = psola(seg + 1e-9, f0, mtof(p["midi"]), seg_len,
                                                 keep_attack=0.0, keep_release=0.0)
                    pos += seg_len
            # gentle vibrato-like amplitude shimmer on long notes
            tt = np.arange(len(y)) / SR
            y *= 1 + 0.06 * np.sin(2 * np.pi * 5.2 * tt) * np.minimum(1, tt / 0.3)
            add(buf, n["t"], y)
            i = j
    return buf


# ----------------------------------------------------------------------------- full mix
def render_audio(song):
    total = song.song_end + 1.5
    N = int(total * SR) + SR
    mel = np.zeros(N); acc = np.zeros(N); bass = np.zeros(N); bells = np.zeros(N); pads = np.zeros(N)
    for n in song.notes:
        f = mtof(n["midi"])
        add(mel, n["t"], celesta(f, n["dur"]))
        if not n["vocal"]:
            add(mel, n["t"], 0.6 * pluck(f, n["dur"] + 0.3, decay=1.5))
    chords, win = choose_chords(song, song.song_end)
    for w, name in enumerate(chords):
        root, pcs = CHORDS[name]
        t0 = w * win
        if t0 >= song.song_end:
            break
        rootm = 41 + ((root - 5) % 12)   # bass around F2
        if rootm > 47:
            rootm -= 12
        fifth = rootm + 7
        add(bass, t0, pluck(mtof(rootm), 2 * EIGHTH, bright=0.5, decay=3))
        add(bass, t0 + 2 * EIGHTH, pluck(mtof(fifth if w % 2 else rootm), 2 * EIGHTH, bright=0.5, decay=3))
        voicing = [m for m in range(53, 66) if m % 12 in pcs][:3]
        for off in (EIGHTH, 3 * EIGHTH):
            for m in voicing:
                add(acc, t0 + off, pluck(mtof(m), EIGHTH * 1.2, bright=0.8, decay=6))
        add(pads, t0, pad([mtof(m) for m in voicing], win + 0.05))
    np.random.seed(7)
    k = 0
    t = song.intro_end - 8 * EIGHTH
    t = max(0.0, t)
    while t < song.song_end - 4 * EIGHTH:
        add(bells, t, sleigh(0.12) * (1.0 if k % 2 == 0 else 0.55))
        t += EIGHTH; k += 1
    voc = render_vocals(song, total)[:N]

    def norm(x):
        m = np.abs(x).max()
        return x / m if m > 0 else x
    mix_l = 1.0 * norm(voc) + 0.30 * norm(mel) + 0.30 * norm(acc) + 0.40 * norm(bass) + 0.12 * norm(pads) + 0.10 * norm(bells)
    # tiny stereo spread: accompaniment slightly left, melody slightly right
    mix_r = 1.0 * norm(voc) + 0.36 * norm(mel) + 0.24 * norm(acc) + 0.40 * norm(bass) + 0.12 * norm(pads) + 0.13 * norm(bells)
    st = np.stack([mix_l, mix_r], 1)
    st = np.tanh(st * 0.9)
    st /= np.abs(st).max() * 1.05
    st = st[:int(total * SR)]
    out = os.path.join(HERE, "grant_season_song.wav")
    with wave.open(out, "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())
    return out, total


# ----------------------------------------------------------------------------- video
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"
EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
GOLD = (255, 205, 80)
DIM = (205, 225, 210)
_emoji_cache = {}


def emoji_img(ch, size):
    key = (ch, size)
    if key not in _emoji_cache:
        f = ImageFont.truetype(EMOJI_FONT, 109)
        im = Image.new("RGBA", (136, 128), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((0, 0), ch, font=f, embedded_color=True)
        im = im.crop(im.getbbox())
        im.thumbnail((size, size), Image.LANCZOS)
        _emoji_cache[key] = im
    return _emoji_cache[key]


def make_background():
    bg = Image.new("RGB", (W, H))
    top, bot = np.array([18, 70, 48]), np.array([8, 30, 22])
    grad = (top[None, :] * (1 - np.linspace(0, 1, H)[:, None]) + bot[None, :] * np.linspace(0, 1, H)[:, None])
    arr = np.repeat(grad[:, None, :], W, 1).astype(np.uint8)
    bg = Image.fromarray(arr)
    d = ImageDraw.Draw(bg)
    # candy-cane border
    for x in range(-40, W + 40, 40):
        d.polygon([(x, 0), (x + 20, 0), (x + 32, 12), (x + 12, 12)], fill=(200, 30, 40))
        d.polygon([(x, H - 12), (x + 20, H - 12), (x + 32, H), (x + 12, H)], fill=(200, 30, 40))
    d.rectangle([0, 12, W, 14], fill=(240, 240, 240)); d.rectangle([0, H - 14, W, H - 12], fill=(240, 240, 240))
    tf = ImageFont.truetype(FONT_SERIF, 40)
    title = "The 12 Days of Grant Season"
    tw = d.textlength(title, font=tf)
    d.text(((W - tw) / 2, 22), title, font=tf, fill=GOLD)
    d.rounded_rectangle([40, 90, 400, 690], radius=28, fill=(10, 40, 30), outline=(200, 30, 40), width=4)
    d.rounded_rectangle([430, 90, 1240, 690], radius=28, fill=(10, 40, 30), outline=(60, 120, 80), width=2)
    return bg


class Snow:
    def __init__(self, n=90):
        rnd = random.Random(3)
        self.p = [(rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(15, 45), rnd.uniform(1, 3.2)) for _ in range(n)]

    def draw(self, d, t):
        for x, y, v, r in self.p:
            yy = (y + v * t) % H
            xx = (x + 12 * math.sin(t * 0.6 + y)) % W
            d.ellipse([xx - r, yy - r, xx + r, yy + r], fill=(235, 240, 245))


def wrap_line(syls, font, maxw, d):
    """Split syllable tokens into visual rows by word."""
    rows, cur, curw = [], [], 0
    words, wcur = [], []
    for s in syls:
        wcur.append(s)
        if s[1]:
            words.append(wcur); wcur = []
    if wcur:
        words.append(wcur)
    for wd in words:
        txt = "".join(x[0] for x in wd) + " "
        ww = d.textlength(txt, font=font)
        if cur and curw + ww > maxw:
            rows.append(cur); cur, curw = [], 0
        cur += wd; curw += ww
    if cur:
        rows.append(cur)
    return rows


def render_video(song, wav, total):
    out = os.path.join(HERE, "grant_season_song.mp4")
    bg = make_background()
    snow = Snow()
    big = ImageFont.truetype(FONT_SERIF, 150)
    lab = ImageFont.truetype(FONT_B, 30)
    small = ImageFont.truetype(FONT_B, 22)
    title_big = ImageFont.truetype(FONT_SERIF, 72)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                             "-c:a", "aac", "-b:a", "192k", "-shortest", out], stdin=subprocess.PIPE)
    nframes = int(total * FPS)
    layout_cache = {}
    for fi in range(nframes):
        t = fi / FPS
        im = bg.copy()
        d = ImageDraw.Draw(im)
        snow.draw(d, t)
        if t < song.intro_end:
            # title card
            d.rectangle([40, 90, 1240, 690], fill=(10, 40, 30))
            for i, line in enumerate(["The 12 Days of", "Grant Season"]):
                tw = d.textlength(line, font=title_big)
                d.text(((W - tw) / 2, 220 + i * 95), line, font=title_big, fill=GOLD)
            sub = "a lab-life carol  •  sing along!"
            tw = d.textlength(sub, font=lab)
            d.text(((W - tw) / 2, 440), sub, font=lab, fill=DIM)
            em = emoji_img("\U0001F42D", 90)
            im.paste(em, (W // 2 - 160, 510), em)
            em = emoji_img("\U0001F52C", 90)
            im.paste(em, (W // 2 - 45, 510), em)
            em = emoji_img("⏰", 90)
            im.paste(em, (W // 2 + 70, 510), em)
        else:
            vi = max(i for i, v in enumerate(song.verses) if v["start"] <= t)
            v = song.verses[vi]
            # left panel: day number + current gift emoji
            day = v["day"]
            d.text((220, 112), "DAY", font=lab, fill=DIM, anchor="mt")
            d.text((220, 150), str(day), font=big, fill=GOLD, anchor="mt")
            cur_line = 0
            for li, ln in enumerate(v["lines"]):
                if ln["syls"][0][2] <= t:
                    cur_line = li
            ln = v["lines"][cur_line]
            ek = ln["emoji"] if ln["emoji"] else day
            # pulse on the beat
            pulse = 1 + 0.06 * max(0, math.cos((t - ln["syls"][0][2]) / EIGHTH * math.pi))
            sz = int(190 * pulse)
            em = emoji_img(EMOJI[ek], sz)
            im.paste(em, (220 - em.width // 2, 440 - em.height // 2 + 20), em)
            cap = "new this verse!" if cur_line == 0 else ""
            if cap:
                d.text((220, 630), cap, font=small, fill=DIM, anchor="mt")
            # right panel: lyrics
            if vi not in layout_cache:
                n_lines = len(v["lines"])
                fs = 34 if n_lines <= 6 else (30 if n_lines <= 9 else 26)
                font = ImageFont.truetype(FONT_B, fs)
                rows = []
                for li, l in enumerate(v["lines"]):
                    maxw = 720 if l["kind"] == "head" else 680
                    for ri, r in enumerate(wrap_line(l["syls"], font, maxw, d)):
                        rows.append((li, ri, r))
                rh = min(int(fs * 1.45), int(560 / len(rows)))
                y0 = 110 + max(0, (570 - rh * len(rows)) // 2)
                layout_cache[vi] = (font, rows, rh, y0)
            font, rows, rh, y0 = layout_cache[vi]
            for k, (li, ri, r) in enumerate(rows):
                y = y0 + k * rh
                l = v["lines"][li]
                x = 470
                if l["kind"] == "item":
                    if ri == 0:
                        e = emoji_img(EMOJI[l["emoji"]], int(rh * 0.8))
                        im.paste(e, (x, y + (rh - e.height) // 2 - 2), e)
                    x += int(rh * 0.8) + 14
                if li == cur_line:
                    d.rounded_rectangle([455, y - 2, 1225, y + rh - 4], radius=10, fill=(30, 85, 55))
                    if l["kind"] == "item" and ri == 0:
                        e = emoji_img(EMOJI[l["emoji"]], int(rh * 0.8))
                        im.paste(e, (470, y + (rh - e.height) // 2 - 2), e)
                for disp, sp, st in r:
                    txt = disp + (" " if sp else "")
                    col = GOLD if st <= t else (DIM if li >= cur_line else (150, 175, 160))
                    d.text((x, y + 2), txt, font=font, fill=col)
                    x += d.textlength(txt, font=font)
        if t > song.song_end - 0.2:
            a = min(1, (t - song.song_end + 0.2) / 1.2)
            d.rectangle([0, 0, W, H], fill=None)
            ov = Image.new("RGB", (W, H), (8, 30, 22))
            od = ImageDraw.Draw(ov)
            msg = "Good luck with your submission!"
            tw = od.textlength(msg, font=title_big)
            od.text(((W - tw) / 2, 300), msg, font=title_big, fill=GOLD)
            im = Image.blend(im, ov, a)
        proc.stdin.write(im.tobytes())
        if fi % (FPS * 20) == 0:
            print(f"  video {t:6.1f}/{total:.1f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    return out


if __name__ == "__main__":
    song = build_song()
    print(f"song length: {song.song_end:.1f}s, {len(song.notes)} notes")
    wav, total = render_audio(song)
    print("audio:", wav)
    if os.environ.get("AUDIO_ONLY"):
        raise SystemExit
    total -= 0.05
    print("video:", render_video(song, wav, total))
