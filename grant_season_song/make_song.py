#!/usr/bin/env python3
"""Build "The 12 Days of Grant Season": synthesized music + sung vocals + karaoke video.

Melody: traditional "Twelve Days of Christmas" (Frederic Austin, 1909; public domain), key of F.
Needs: numpy, Pillow, ffmpeg, piper-tts, pyworld, and these Piper voices (.onnx + .onnx.json) in ./voices,
from huggingface.co/rhasspy/piper-voices: en_US amy, lessac, kristin, ryan, joe (medium) and en_GB alba (medium).
Usage: python3 make_song.py  -> writes grant_season_song.mp4 (+ .wav) next to this script.
"""
import os, re, subprocess, tempfile, wave, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
EIGHTH = 0.32            # seconds per eighth note (quarter ~ 94 bpm)
TRANSPOSE = -5           # sing in C major instead of F: a comfortable range for the voice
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
    6:  ("Six room book-ings (HBI~Core)", "c2 G1+A1 B1 B1", None),   # "(...)" is shown, not sung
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
            toks.append((s.replace("~", " ") + ("-" if seps[i] == "_" else ""), i == len(syls) - 1))
    return toks


def say_of(s):
    k = re.sub(r"[^a-z]", "", s.lower())
    return SAY.get(k, k)


class Song:
    def __init__(self):
        self.notes = []     # (t, dur, midi, say or None, vocal bool)
        self.verses = []    # list of dict(day, start, end, lines=[{syls:[(text,space,t)], emoji_day}])
        self.t = 0.0

    def phrase(self, text, notes, line, vocal=True, tutti=False):
        all_toks = tokenize(text)
        extra = [t for t in all_toks if t[0].startswith("(") and t[0].endswith(")")]   # shown, not sung
        toks = [t for t in all_toks if t not in extra]
        nl = parse_notes(notes)
        assert len(toks) == len(nl), (text, len(toks), len(nl))
        # word membership for every syllable
        words, cur = [], []
        for disp, sp in toks:
            cur.append(disp)
            if sp or disp.endswith("-"):
                words.append(cur); cur = []
        winfo = []
        for wd in words:
            for k in range(len(wd)):
                winfo.append((tuple(wd), k))
        for (disp, sp), parts, (wd, k) in zip(toks, nl, winfo):
            line["syls"].append((disp, sp, self.t))
            total = sum(d for _, d in parts) * EIGHTH
            first = True
            for midi, d in parts:
                self.notes.append(dict(t=self.t, dur=d * EIGHTH, midi=midi,
                                       say=say_of(disp) if (vocal and first) else None,
                                       sdur=total, vocal=vocal, word=wd, syl=k, tutti=tutti))
                first = False
                self.t += d * EIGHTH
        for disp, sp in extra:
            line["syls"].append((disp, sp, self.t - 0.01))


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
            s.phrase(text, notes, ln, tutti=(k == 5))
            v["lines"].append(ln)
        ln = {"syls": [], "emoji": 1, "kind": "item"}
        s.phrase(*(FINAL_V1 if day == 1 else FINAL), ln, tutti=True)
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
    return 440.0 * 2 ** ((m + TRANSPOSE - 69) / 12)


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


# ----------------------------------------------------------------------------- vocals: a small carol choir
# Each singer is a Piper neural voice; WORLD re-pitches and re-times every syllable to the melody.
VOICE_DIR = os.path.join(HERE, "voices")
FRAME_MS = 5.0
# part: melody | men (melody an octave lower) | alto (harmony below the melody)
SINGERS = [
    dict(model="en_US-amy-medium",     part="melody", gain=1.00, pan=0.00, cents=0,  delay=0.000, vib=5.3, seed=1,
         lead=True),
    dict(model="en_US-lessac-medium",  part="melody", gain=0.45, pan=-0.45, cents=6,  delay=0.006, vib=5.0, seed=2),
    dict(model="en_GB-alba-medium",    part="melody", gain=0.38, pan=0.45, cents=-5, delay=0.009, vib=5.7, seed=3),
    dict(model="en_US-kristin-medium", part="alto",   gain=0.30, pan=-0.25, cents=4,  delay=0.004, vib=5.4, seed=4),
    dict(model="en_US-ryan-medium",    part="men",    gain=0.42, pan=0.30, cents=-4, delay=0.007, vib=5.1, seed=5),
    dict(model="en_US-joe-medium",     part="men",    gain=0.32, pan=-0.35, cents=5,  delay=0.010, vib=4.8, seed=6),
]
# the background choir's sustained "oooh" chords: (voice, lowest note, highest note) in song (F-major) pitches
PAD_VOICES = [("en_US-lessac-medium", 60, 69, -0.5), ("en_GB-alba-medium", 57, 65, 0.5),
              ("en_US-kristin-medium", 53, 62, -0.2), ("en_US-ryan-medium", 46, 55, 0.3),
              ("en_US-joe-medium", 41, 50, -0.35)]
_voices = {}
_cache = {}


def get_voice(model):
    if model not in _voices:
        from piper import PiperVoice
        _voices[model] = PiperVoice.load(os.path.join(VOICE_DIR, model + ".onnx"))
    return _voices[model]


VOWELS = set("aeiouæɑɒɔəɛɜɪʊʌᵻɚɐɝy")
DIPHTHONGS = {"aɪ", "eɪ", "oʊ", "aʊ", "ɔɪ", "əʊ"}
SHORT = set("ɛɪæʌʊɒ")
ONSETS = {"st", "stɹ", "sk", "skɹ", "sp", "spɹ", "tɹ", "dɹ", "kɹ", "pɹ", "bɹ", "ɡɹ", "fɹ", "θɹ", "pl", "bl",
          "kl", "ɡl", "fl", "sl", "sm", "sn", "sw", "tw", "kw", "dʒ", "tʃ", "vj", "kj", "fj", "mj", "bj",
          "pj", "hj", "nj"}
STRESS = set("ˈˌ")
WORD_PHONES = {"a": ["ə"]}           # sung "uh", not the letter A


def phonemize_word(model, w):
    out = []
    for sent in get_voice(model).phonemize(w):
        out += [p for p in sent if p not in " .,!?:;ʲ"]
    return out


def split_syllables(ph, n):
    """Split a word's phoneme list into n syllables at vowel nuclei."""
    nuclei, i = [], 0
    while i < len(ph):
        if ph[i] in VOWELS:
            j = i + 1
            if j < len(ph) and ph[i] + ph[j] in DIPHTHONGS:
                j += 1
            while j < len(ph) and ph[j] == "ː":
                j += 1
            nuclei.append((i, j)); i = j
        else:
            i += 1
    if not nuclei:
        return None
    while len(nuclei) > n:                       # e.g. "hours" -> aʊ + ɚ sung as one
        a, b = nuclei[-2], nuclei[-1]
        nuclei[-2:] = [(a[0], b[1])]
    if len(nuclei) < n:
        return None
    cuts = [0]
    for (s0, e0), (s1, e1) in zip(nuclei, nuclei[1:]):
        cons = [k for k in range(e0, s1) if ph[k] not in STRESS]
        stress_pos = [k for k in range(e0, s1) if ph[k] in STRESS]
        short_stressed = (e0 - s0 == 1 and ph[s0] in SHORT and s0 > 0 and ph[s0 - 1] in STRESS)
        j = len(cons)
        for jj in range(len(cons)):
            if len(cons) - jj == 1 or "".join(ph[c] for c in cons[jj:]) in ONSETS:
                j = jj
                break
        if short_stressed and j == 0 and len(cons) == 1 and ph[cons[0]] not in ("ɾ",):
            j = 1
        cut = cons[j] if j < len(cons) else s1
        if stress_pos and stress_pos[0] < cut:
            cut = stress_pos[0]
        cuts.append(cut)
    cuts.append(len(ph))
    return [ph[a:b] for a, b in zip(cuts, cuts[1:])]


_word_cache = {}


def syllable_phonemes(model, word, k):
    """Phonemes for syllable k of a displayed word (tuple of display syllables)."""
    key = (model, word)
    if key not in _word_cache:
        clean = [re.sub(r"[^A-Za-z']", "", s) for s in word]
        n = len(word)
        if n > 1 and all(len(c) == 1 and c.isupper() for c in clean if c):      # acronyms: P.-I.
            res = [phonemize_word(model, c) for c in clean]
        else:
            w = "".join(clean).lower()
            ph = WORD_PHONES.get(w) or phonemize_word(model, w)
            res = [ph] if n == 1 else split_syllables(ph, n)
        if res is None:                                                   # fallback: respellings
            res = [phonemize_word(model, say_of(s)) for s in word]
        _word_cache[key] = res
    return _word_cache[key][k]


def syllable_world(model, phones):
    """WORLD parameters (f0, sp, ap) for one syllable spoken by `model`."""
    key = (model, tuple(phones))
    if key in _cache:
        return _cache[key]
    import pyworld as pw
    from piper import SynthesisConfig
    v = get_voice(model)
    ids = v.phonemes_to_ids(list(phones))
    cfg = SynthesisConfig(length_scale=1.3, noise_scale=0.5, noise_w_scale=0.8)
    x = v.phoneme_ids_to_audio(ids, cfg)
    if isinstance(x, tuple):
        x = x[0]
    x = np.asarray(x, dtype=np.float64).ravel()
    if np.abs(x).max() > 2:
        x = x / 32768.0
    sr = v.config.sample_rate
    n_out = int(len(x) * SR / sr)
    x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
    env = np.convolve(np.abs(x), np.ones(256) / 256, 'same')
    idx = np.where(env > 0.012 * env.max())[0]
    x = x[max(0, idx[0] - 200): idx[-1] + 200]
    f0, sp, ap = pw.wav2world(x, SR, frame_period=FRAME_MS)
    _cache[key] = (f0, sp, ap)
    return _cache[key]


def sing_syllable(model, phones, pitches, out_len_s, prev_hz, singer, rng):
    """Sing one syllable. pitches: list of (hz, dur_s) for the notes it spans (melisma)."""
    import pyworld as pw
    f0, sp, ap = syllable_world(model, phones)
    n_in = len(f0)
    n_out = max(4, int(out_len_s * 1000 / FRAME_MS))
    voiced = np.where(f0 > 0)[0]
    v0, v1 = (voiced[0], voiced[-1]) if len(voiced) else (0, n_in - 1)
    on, coda = v0, n_in - 1 - v1             # consonant frames before/after the vowel
    on_keep = min(on, 18)                    # carol singers move quickly onto the vowel
    coda_keep = min(coda, 16)
    mid_out = n_out - on_keep - coda_keep
    if mid_out < 4:
        idx = np.linspace(0, n_in - 1, n_out)
    else:
        a = np.linspace(v0 - on_keep, v0, on_keep, endpoint=False) if on_keep else np.array([])
        b = np.linspace(v0, v1, mid_out)
        c = np.linspace(v1 + 1, v1 + coda_keep, coda_keep) if coda_keep else np.array([])
        idx = np.concatenate([a, b, c])
    idx = np.clip(np.round(idx).astype(int), 0, n_in - 1)
    sp2, ap2 = sp[idx].copy(), ap[idx].copy()
    # pitch contour
    tgt = np.zeros(n_out)
    pos = 0
    for k, (hz, d) in enumerate(pitches):
        n = n_out - pos if k == len(pitches) - 1 else int(d * 1000 / FRAME_MS)
        tgt[pos:pos + n] = hz
        pos += n
    tgt[pos:] = pitches[-1][0]
    logt = np.log(tgt) + singer["cents"] / 1200 * np.log(2)
    ker = np.ones(10) / 10                                   # smooth melisma glides (~50 ms)
    logt = np.convolve(np.pad(logt, (5, 4), mode='edge'), ker, 'valid')[:n_out]
    if prev_hz:                                              # legato slide from the previous note
        g = min(12, n_out // 3)
        logt[:g] = np.linspace(np.log(prev_hz), logt[g], g, endpoint=False)
    else:                                                    # small natural scoop up into the note
        g = min(12, n_out // 3)
        logt[:g] += np.linspace(-0.035, 0, g)
    t = np.arange(n_out) * FRAME_MS / 1000
    # vibrato that blooms on held notes, plus a little natural pitch wander
    depth = 0.022 * np.clip((t - 0.22) / 0.30, 0, 1)
    logt += depth * np.sin(2 * np.pi * singer["vib"] * t + rng.uniform(0, 6.28))
    logt += 0.004 * np.sin(2 * np.pi * rng.uniform(0.6, 1.4) * t + rng.uniform(0, 6.28))
    f02 = np.exp(logt)
    src_v = f0[idx] > 0
    span = (idx >= v0) & (idx <= v1)
    f02[~(src_v | span)] = 0.0
    ap2[span & ~src_v] = ap2[span & ~src_v] * 0.5
    ap2[span] = ap2[span] * 0.85 + 0.15 * ap2[span].min()   # slightly purer, more "sung" vowel
    y = pw.synthesize(np.ascontiguousarray(f02), np.ascontiguousarray(sp2), np.ascontiguousarray(ap2),
                      SR, frame_period=FRAME_MS)
    y = y[:int(out_len_s * SR)]
    # even loudness per syllable
    fr = 512
    if len(y) > fr:
        r = np.sqrt(np.convolve(y ** 2, np.ones(fr) / fr, 'same'))
        ref = np.percentile(r, 90)
        if ref > 1e-5:
            y = y * (0.12 / ref)
    # phrasing: long notes swell gently and taper off like a held carol note
    tt = np.arange(len(y)) / SR
    if out_len_s > 0.6:
        y *= 0.85 + 0.15 * np.sin(np.pi * np.clip(tt / out_len_s, 0, 1)) ** 0.7
    fade_in, fade_out = int(0.012 * SR), int(min(0.08, 0.25 * out_len_s) * SR)
    if len(y) > fade_in + fade_out:
        y[:fade_in] *= np.linspace(0, 1, fade_in)
        y[-fade_out:] *= np.linspace(1, 0, fade_out) ** 1.5
    return y


def harmony_note(midi, t, chords, win):
    """Alto line: highest chord tone a third to a sixth below the melody."""
    root, pcs = CHORDS[chords[min(int(t / win), len(chords) - 1)]]
    cands = [m for m in range(midi - 9, midi - 2) if m % 12 in pcs]
    return max(cands) if cands else midi - 5


def render_singer(song, total, singer, chords, win):
    model = singer["model"]
    rng = np.random.default_rng(singer["seed"])
    buf = np.zeros(int(total * SR) + SR)
    notes = song.notes
    prev_hz, prev_end = None, -1
    i = 0
    while i < len(notes):
        n = notes[i]
        if not n["vocal"] or n["say"] is None or (not singer.get("lead") and not n.get("tutti")):
            i += 1
            continue
        parts = [n]
        j = i + 1
        while j < len(notes) and notes[j]["vocal"] and notes[j]["say"] is None:
            parts.append(notes[j]); j += 1

        def part_midi(p):
            if singer["part"] == "men":
                return p["midi"] - 12
            if singer["part"] == "alto":
                return harmony_note(p["midi"], p["t"], chords, win)
            return p["midi"]
        sung = sum(p["dur"] for p in parts)
        out_len = sung + (0.03 if sung < 0.5 else -0.05)    # legato, with a breath after held notes
        glide = prev_hz if (n["t"] - prev_end) < 0.08 else None
        pitches = [(mtof(part_midi(p)), p["dur"]) for p in parts]
        y = sing_syllable(model, syllable_phonemes(model, n["word"], n["syl"]), pitches, out_len, glide, singer, rng)
        start = n["t"] + singer["delay"] + (0 if singer.get("lead") else rng.uniform(-0.004, 0.006))
        add(buf, max(0.0, start), y)
        prev_hz, prev_end = pitches[-1][0], n["t"] + out_len
        i = j
    return buf


def render_pad(song, total, chords, win):
    """Background choir holding the chords on a soft 'oo' vowel."""
    N = int(total * SR) + SR
    out = np.zeros((N, 2))
    groups = []
    for w, name in enumerate(chords):
        t0 = w * win
        if t0 < song.intro_end - 1e-6 or t0 >= song.song_end:
            continue
        if groups and groups[-1][0] == name and groups[-1][1] + groups[-1][2] >= t0 - 1e-6:
            groups[-1][2] += win
        else:
            groups.append([name, t0, win])
    oo = ["ˈ", "u", "ː"]
    for model, lo, hi, pan in PAD_VOICES:
        rng = np.random.default_rng(abs(hash(model)) % 1000)
        singer = dict(cents=rng.uniform(-6, 6), vib=rng.uniform(4.8, 5.6))
        buf = np.zeros(N)
        prev_note = None
        for name, t0, dur in groups:
            root, pcs = CHORDS[name]
            cands = [m for m in range(lo, hi + 1) if m % 12 in pcs]
            if not cands:
                continue
            # move as little as possible between chords (smooth voice leading)
            m = min(cands, key=lambda c: abs(c - prev_note) if prev_note else abs(c - (lo + hi) / 2))
            prev_note = m
            y = sing_syllable(model, oo, [(mtof(m), dur + 0.25)], dur + 0.25, None, singer, rng)
            tt = np.arange(len(y)) / SR
            env = np.minimum(1, tt / 0.25) * np.minimum(1, (len(y) / SR - tt) / 0.30)
            add(buf, max(0.0, t0 - 0.05), y * env)
        buf = fft_filter(buf, lo=90, hi=5000)
        buf = buf / (rms(buf) + 1e-9)
        ang = (pan + 1) * math.pi / 4
        out[:, 0] += buf * math.cos(ang)
        out[:, 1] += buf * math.sin(ang)
    return out


def render_vocals(song, total, chords=None, win=None):
    """Return the choir as a stereo array (N, 2)."""
    if chords is None:
        chords, win = choose_chords(song, song.song_end)
    N = int(total * SR) + SR
    choir = np.zeros((N, 2))
    for s in SINGERS:
        print(f"  singing: {s['model']} ({s['part']})", flush=True)
        y = render_singer(song, total, s, chords, win)[:N]
        y = fft_filter(y, lo=(80 if s["part"] == "men" else 120), hi=9000)
        y = y / (rms(y) + 1e-9) * s["gain"]
        ang = (s["pan"] + 1) * math.pi / 4
        choir[:, 0] += y * math.cos(ang)
        choir[:, 1] += y * math.sin(ang)
    print("  choir pad (oooh)", flush=True)
    pad_ = render_pad(song, total, chords, win)[:N]
    choir += pad_ / (rms(pad_.mean(1)) + 1e-9) * PAD_LEVEL
    return choir


PAD_LEVEL = 0.22

# ----------------------------------------------------------------------------- carol accompaniment + mix
def fft_filter(x, lo=None, hi=None):
    """Zero-phase band filter with soft edges, via FFT."""
    n = len(x)
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1 / SR)
    g = np.ones_like(f)
    if lo:
        g *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        g *= 1 / (1 + (f / hi) ** 4)
    if X.ndim == 2:
        g = g[:, None]
    return np.fft.irfft(X * g, n, axis=0)


def rms(x):
    nz = x[np.abs(x) > 1e-4]
    return np.sqrt(np.mean(nz ** 2)) if len(nz) else 1.0


def compress(x, thresh=0.5, ratio=3.0, att=0.005, rel=0.12):
    env = np.abs(x)
    blk = 64
    nb = len(x) // blk + 1
    pad_ = np.zeros(nb * blk); pad_[:len(env)] = env
    pk = pad_.reshape(nb, blk).max(1)
    sm = np.zeros(nb)
    a_att = math.exp(-blk / (att * SR)); a_rel = math.exp(-blk / (rel * SR))
    s = 0.0
    for k in range(nb):
        c = a_att if pk[k] > s else a_rel
        s = c * s + (1 - c) * pk[k]
        sm[k] = s
    gain = np.ones(nb)
    over = sm > thresh
    gain[over] = (thresh * (sm[over] / thresh) ** (1 / ratio)) / sm[over]
    g = np.interp(np.arange(len(x)), np.arange(nb) * blk + blk / 2, gain)
    return x * g


def organ(freqs, dur, level=1.0):
    n = int((dur + 0.15) * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for f in freqs:
        for h, a in [(1, 1.0), (2, 0.55), (3, 0.30), (4, 0.22), (6, 0.10), (8, 0.06)]:
            if f * h < 9000:
                sig += a * np.sin(2 * np.pi * f * h * t + h)
    sig *= 1 + 0.04 * np.sin(2 * np.pi * 5.8 * t)            # gentle tremulant
    env = np.minimum(1, t / 0.06) * np.minimum(1, (n - np.arange(n)) / (0.15 * SR))
    return sig * env * level / max(1, len(freqs))


def chime(f, dur=3.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for r, a, d in [(1.0, 1.0, 1.2), (2.0, 0.5, 1.8), (3.0, 0.3, 2.4), (4.2, 0.25, 3.0), (5.4, 0.15, 4.0)]:
        sig += a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d)
    return sig * np.minimum(1, t / 0.002)


def reverb(x, rt60=2.4, pre=0.025, seed=11):
    """Convolution reverb with a synthetic church-like impulse response. x: (N, 2)."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        noise = rng.standard_normal(n)
        bright = fft_filter(noise, lo=300, hi=7000) * np.exp(-6.9 * t / (rt60 * 0.55))
        dark = fft_filter(noise, lo=120, hi=2500) * np.exp(-6.9 * t / rt60)
        ir = np.concatenate([np.zeros(int(pre * SR)), 0.6 * bright + dark])
        ir /= np.sqrt(np.sum(ir ** 2))
        # block FFT convolution (overlap-add)
        B = 1 << 17
        L = B + len(ir) - 1
        nfft = 1 << int(math.ceil(math.log2(L)))
        IR = np.fft.rfft(ir, nfft)
        y = np.zeros(len(x) + len(ir))
        for s in range(0, len(x), B):
            seg = x[s:s + B, ch]
            conv = np.fft.irfft(np.fft.rfft(seg, nfft) * IR, nfft)[:len(seg) + len(ir) - 1]
            y[s:s + len(conv)] += conv
        out[:, ch] = y[:len(x)]
    return out


def render_audio(song):
    total = song.song_end + 3.0
    N = int(total * SR) + SR
    chords, win = choose_chords(song, song.song_end)

    # --- organ: sustained chords (merged when the harmony doesn't change) + pedal bass
    org = np.zeros(N); pedal = np.zeros(N)
    groups = []
    for w, name in enumerate(chords):
        if w * win >= song.song_end:
            break
        if groups and groups[-1][0] == name:
            groups[-1][1] += 1
        else:
            groups.append([name, 1, w * win])
    for name, cnt, t0 in groups:
        root, pcs = CHORDS[name]
        dur = cnt * win
        voicing = [m for m in range(55, 70) if m % 12 in pcs][:4]
        add(org, t0, organ([mtof(m) for m in voicing], dur))
        rootm = 41 + ((root - 5) % 12)
        if rootm > 47:
            rootm -= 12
        add(pedal, t0, organ([mtof(rootm)], dur))
    # --- celesta doubling the tune (soft), fuller in the instrumental intro
    bell = np.zeros(N)
    for n in song.notes:
        add(bell, n["t"], celesta(mtof(n["midi"] + 12), n["dur"]) * (1.0 if not n["vocal"] else 0.35))
    # --- a church chime at the start of every verse
    chimes = np.zeros(N)
    for v in song.verses:
        add(chimes, v["start"], chime(mtof(60 + 12)))
    add(chimes, 0.0, chime(mtof(60 + 12)))
    # --- light sleigh bells
    jingle = np.zeros(N)
    k, t = 0, 0.0
    np.random.seed(7)
    while t < song.song_end - 4 * EIGHTH:
        add(jingle, t, sleigh(0.10) * (1.0 if k % 2 == 0 else 0.45))
        t += EIGHTH; k += 1
    jingle = fft_filter(jingle, lo=5000, hi=12000)

    choir = render_vocals(song, total, chords, win)[:N]
    choir = choir / (np.abs(choir).max() + 1e-9)
    choir = np.stack([compress(choir[:, 0], 0.45, 2.5), compress(choir[:, 1], 0.45, 2.5)], 1)

    def st(x, pan):
        ang = (pan + 1) * math.pi / 4
        return np.stack([x * math.cos(ang), x * math.sin(ang)], 1)
    lv = dict(org=0.20, pedal=0.20, bell=0.10, chimes=0.10, jingle=0.035)
    inst = (st(org / rms(org) * lv["org"], -0.15) + st(pedal / rms(pedal) * lv["pedal"], 0.0)
            + st(bell / rms(bell) * lv["bell"], 0.3) + st(chimes / rms(chimes) * lv["chimes"], 0.0)
            + st(jingle / rms(jingle) * lv["jingle"], 0.2))
    choir = choir / rms(choir.mean(1)) * 0.55
    dry = choir + inst
    wet = reverb(fft_filter(choir, lo=250) * 0.7 + inst * 0.9, rt60=2.0)
    mix = dry + 0.18 * wet
    mix = mix / np.abs(mix).max()
    mix = np.stack([compress(mix[:, 0], 0.35, 3.0, rel=0.25), compress(mix[:, 1], 0.35, 3.0, rel=0.25)], 1)
    mix *= 0.89 / np.abs(mix).max()
    mix = mix[:int(total * SR)]
    fade = int(2.0 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    out = os.path.join(HERE, "grant_season_song.wav")
    with wave.open(out, "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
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
