#!/usr/bin/env python3
"""Build "The 12 Days of Grant Season": orchestral carol backing + sung vocal + karaoke video.

Melody: traditional "Twelve Days of Christmas" (Frederic Austin, 1909; public domain).
Voice: Kokoro-82M neural TTS (hexgrad/Kokoro-82M, Apache-2.0), re-timed and re-pitched with WORLD (pyworld).
Orchestra: General MIDI rendered with FluidSynth + FluidR3_GM soundfont.
Needs: numpy, scipy, Pillow, soundfile, mido, torch, kokoro, pyworld, ffmpeg, espeak-ng, fluidsynth,
fluid-soundfont-gm.  Usage: python3 make_song.py -> grant_season_song.mp4 (+ .wav)
"""
import os, re, subprocess, tempfile, wave, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
EIGHTH = 0.30            # seconds per eighth note (quarter = 100 bpm)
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
        self.pos = 0.0          # musical position in eighth notes
        self.verse = 0

    def phrase(self, text, notes, line, vocal=True, tutti=False, stretch=1.0):
        """stretch: tempo factor for this phrase, or (start, end) for a gradual ritardando."""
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
        plen = sum(d for parts in nl for _, d in parts)
        p0 = self.pos
        line.setdefault("id", id(line))

        def fac(p):
            if isinstance(stretch, tuple):
                f = (p - p0) / plen
                return stretch[0] + (stretch[1] - stretch[0]) * f * f
            return stretch
        for (disp, sp), parts, (wd, k) in zip(toks, nl, winfo):
            line["syls"].append((disp, sp, self.t))
            seg = []
            for midi, d in parts:
                seg.append((midi, d, d * EIGHTH * fac(self.pos + d / 2)))
            total = sum(x[2] for x in seg)
            first = True
            for midi, d, sec in seg:
                self.notes.append(dict(t=self.t, dur=sec, midi=midi, pos=self.pos, len=d,
                                       say=say_of(disp) if (vocal and first) else None,
                                       sdur=total, vocal=vocal, word=wd, syl=k, tutti=tutti,
                                       line=line["id"], verse=self.verse))
                first = False
                self.t += sec
                self.pos += d
        for disp, sp in extra:
            line["syls"].append((disp, sp, self.t - 0.01))


def build_song():
    s = Song()
    # instrumental intro: the "final grant due at three" phrase
    dummy = {"syls": []}
    s.phrase("On the first day of grant sea-son, my P.-I. sent to me", "C1 C1 C2 F1 F1 F2 E.5 E.5 F1 G1 A1 B1 G1 A3",
             dummy, vocal=False)
    s.phrase(*FINAL_V1, dummy, vocal=False, stretch=(1.0, 1.25))
    intro_end = s.t
    for day in range(1, 13):
        s.verse = day
        v = dict(day=day, start=s.t, pos_start=s.pos, lines=[])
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
            s.phrase(text, notes, ln, tutti=(k == 5), stretch=(1.22 if k == 5 else 1.0))   # broaden "Five..."
            v["lines"].append(ln)
        ln = {"syls": [], "emoji": 1, "kind": "item"}
        s.phrase(*(FINAL_V1 if day == 1 else FINAL), ln, tutti=True,
                 stretch=((1.0, 1.7) if day == 12 else 1.0))                                 # big final ritardando
        v["lines"].append(ln)
        v["end"] = s.t
        s.verses.append(v)
    # let the final note ring a little longer
    s.notes[-1]["dur"] += 2 * EIGHTH
    s.notes[-1]["sdur"] += 2 * EIGHTH
    s.song_end = s.t + 4 * EIGHTH
    s.intro_end = intro_end
    s.pos_end = s.pos
    s.pos_arr = np.array([n["pos"] for n in s.notes] + [s.pos, s.pos + 8])
    s.t_arr = np.array([n["t"] for n in s.notes] + [s.t, s.t + 8 * EIGHTH * 1.7])
    return s


# ----------------------------------------------------------------------------- harmony
CHORDS = {
    "F": (5, [5, 9, 0]), "Bb": (10, [10, 2, 5]), "C7": (0, [0, 4, 7, 10]),
    "Gm": (7, [7, 10, 2]), "Dm": (2, [2, 5, 9]), "G7": (7, [7, 11, 2, 5]),
}


def mtof(m):
    return 440.0 * 2 ** ((m + TRANSPOSE - 69) / 12)


def pos_to_time(song, p):
    return float(np.interp(p, song.pos_arr, song.t_arr))


def choose_chords(song):
    """One chord per half bar (4 eighths), chosen from the melody notes it covers."""
    windows = []                                 # (pos0, pos1, chord)
    starts = [0.0] + [v["pos_start"] + 2 for v in song.verses]
    ends = starts[1:] + [song.pos_end]
    prev = "F"
    for a0, b0 in zip(starts, ends):
        p = a0
        while p < b0 - 1e-9:
            a, b = p, min(p + 4, b0)
            best, bs = prev, -1e9
            has_bnat = any(n["midi"] % 12 == 11 and min(b, n["pos"] + n["len"]) > max(a, n["pos"]) for n in song.notes)
            for name, (root, pcs) in CHORDS.items():
                if name == "G7" and not has_bnat:
                    continue
                sc = 0.0
                for n in song.notes:
                    o = min(b, n["pos"] + n["len"]) - max(a, n["pos"])
                    if o <= 0:
                        continue
                    wgt = o * (1.6 if abs(n["pos"] - a) < 1e-6 else 1.0)
                    sc += wgt if n["midi"] % 12 in pcs else -0.6 * wgt
                sc += 0.2 if name == prev else 0
                sc += {"F": 0.1, "Bb": 0.05, "C7": 0.05}.get(name, -0.05)
                if sc > bs:
                    best, bs = name, sc
            windows.append((a, b, best))
            prev = best
            p = b
    # the very first window (pickup) and the end are tonic
    if windows:
        windows[-1] = (windows[-1][0], windows[-1][1], "F")
    return windows


# ----------------------------------------------------------------------------- singing voice
# Kokoro (natural neural TTS) speaks each lyric line in one breath; WORLD then re-times every
# phoneme onto the melody (vowels on the beat, consonants just before it) and re-pitches it.
KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
KSR = 24000
FRAME = 0.005
_k = {}


def kokoro():
    if not _k:
        import sys, types, torch
        stub = types.ModuleType("kokoro.pipeline"); stub.KPipeline = None
        sys.modules.setdefault("kokoro.pipeline", stub)      # we supply phonemes ourselves
        from kokoro.model import KModel
        from huggingface_hub import hf_hub_download
        rep = "hexgrad/Kokoro-82M"
        _k["model"] = KModel(config=hf_hub_download(rep, "config.json"),
                             model=hf_hub_download(rep, "kokoro-v1_0.pth")).eval()
        _k["pack"] = torch.load(hf_hub_download(rep, f"voices/{KOKORO_VOICE}.pt"), weights_only=True)
        _k["torch"] = torch
    return _k


def ipa_phonemes(word):
    """IPA for one word via espeak-ng (as a list of characters)."""
    out = subprocess.run(["espeak-ng", "-q", "-v", "en-us", "--ipa"], input=word, capture_output=True,
                         text=True).stdout
    return [c for c in out.strip() if c not in " \n.,!?:;ʲ_"]


VOWELS = set("aeiouæɑɒɔəɛɜɪʊʌᵻɚɐɝy")
DIPHTHONGS = {"aɪ", "eɪ", "oʊ", "aʊ", "ɔɪ", "əʊ"}
SHORT = set("ɛɪæʌʊɒ")
ONSETS = {"st", "stɹ", "sk", "skɹ", "sp", "spɹ", "tɹ", "dɹ", "kɹ", "pɹ", "bɹ", "ɡɹ", "fɹ", "θɹ", "pl", "bl",
          "kl", "ɡl", "fl", "sl", "sm", "sn", "sw", "tw", "kw", "dʒ", "tʃ", "vj", "kj", "fj", "mj", "bj",
          "pj", "hj", "nj"}
STRESS = set("ˈˌ")
WORD_PHONES = {"a": list("ə"), "the": list("ðə"), "to": list("tuː")}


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
    while len(nuclei) > n:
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
        if short_stressed and j == 0 and len(cons) == 1 and ph[cons[0]] != "ɾ":
            j = 1
        cut = cons[j] if j < len(cons) else s1
        if stress_pos and stress_pos[0] < cut:
            cut = stress_pos[0]
        cuts.append(cut)
    cuts.append(len(ph))
    return [ph[a:b] for a, b in zip(cuts, cuts[1:])]


_word_cache = {}


def syllable_ipa(word, k):
    if word not in _word_cache:
        clean = [re.sub(r"[^A-Za-z']", "", s) for s in word]
        n = len(word)
        if n > 1 and all(len(c) == 1 and c.isupper() for c in clean if c):        # P.-I.
            res = [ipa_phonemes(c) for c in clean]
        else:
            w = "".join(clean).lower()
            ph = WORD_PHONES.get(w) or ipa_phonemes(w)
            res = [ph] if n == 1 else split_syllables(ph, n)
        if res is None:
            res = [ipa_phonemes(say_of(s)) for s in word]
        _word_cache[word] = res
    return _word_cache[word][k]


def to_kokoro(ph):
    """espeak IPA -> Kokoro's phoneme alphabet."""
    s = "".join(ph)
    for a, b in [("aɪ", "I"), ("eɪ", "A"), ("oʊ", "O"), ("əʊ", "O"), ("aʊ", "W"), ("ɔɪ", "Y"),
                 ("dʒ", "ʤ"), ("tʃ", "ʧ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɝ", "ɜɹ")]:
        s = s.replace(a, b)
    s = s.replace("ː", "")
    vocab = kokoro()["model"].vocab
    return "".join(c for c in s if c in vocab)


KVOWELS = set("aeiouæɑɒɔəɛɜɪʊʌᵻɚɐAIOWYᵊ")


def sing_line(sylls, next_onset_time):
    """sylls: list of dict(ph=kokoro str, notes=[(t, dur, hz)], word_end=bool). Returns (start_time, audio@SR)."""
    import pyworld as pw
    from scipy.signal import resample_poly
    K = kokoro()
    # ---- phoneme string for the whole line, remembering where each syllable sits
    ps, spans = "", []
    for s in sylls:
        c0 = len(ps)
        ps += s["ph"]
        spans.append((c0, len(ps)))
        if s["word_end"]:
            ps += " "
    ps = ps.strip()
    ref = K["pack"][min(len(ps), 509) - 1]
    with K["torch"].no_grad():
        out = K["model"](ps, ref, float(os.environ.get("KSPEED", "0.7")), return_output=True)
    x = out.audio.numpy().astype(np.float64)
    dur = out.pred_dur.numpy().astype(int)               # frames of 600 samples, incl. BOS/EOS
    cs = np.concatenate([[0], np.cumsum(dur)]) * 600 / KSR
    st = lambda k: cs[k + 1]                             # start time of character k
    en = lambda k: cs[k + 2]
    # ---- anchor map: target time -> source time
    anchors = []
    plan = []
    for i, (s, (c0, c1)) in enumerate(zip(sylls, spans)):
        vow = [k for k in range(c0, c1) if ps[k] in KVOWELS]
        if not vow:
            vow = [c0]
        v0, v1 = vow[0], vow[-1]
        plan.append(dict(src_on=st(c0), src_v0=st(v0), src_v1=en(v1), src_end=en(c1 - 1)))
    for i, (s, p) in enumerate(zip(sylls, plan)):
        T = s["notes"][0][0]
        note_end = s["notes"][-1][0] + s["notes"][-1][1]
        on_src = p["src_v0"] - p["src_on"]
        cap = 0.13 if i == 0 else min(0.13, 0.5 * (T - sylls[i - 1]["notes"][0][0]))
        on_t = min(on_src, cap)
        coda_src = p["src_end"] - p["src_v1"]
        coda_t = min(coda_src, 0.11)
        if i + 1 < len(sylls):
            nxt = sylls[i + 1]["notes"][0][0]
            nxt_on = min(plan[i + 1]["src_v0"] - plan[i + 1]["src_on"], 0.13, 0.5 * (nxt - T))
            end_t = nxt - nxt_on
        else:
            end_t = min(note_end, next_onset_time) - 0.05
        v_end = end_t - coda_t
        if v_end - T < 0.05:                              # very short note: squeeze consonants
            v_end = T + max(0.05, 0.6 * (end_t - T))
            coda_t = max(0.0, end_t - v_end)
        anchors += [(T - on_t, p["src_on"]), (T, p["src_v0"]), (v_end, p["src_v1"]), (v_end + coda_t, p["src_end"])]
    tt = np.array([a[0] for a in anchors]); ts = np.array([a[1] for a in anchors])
    for k in range(1, len(tt)):                         # keep strictly increasing
        tt[k] = max(tt[k], tt[k - 1] + 1e-4)
        ts[k] = max(ts[k], ts[k - 1])
    # ---- WORLD analysis of the spoken line
    f0, tpos = pw.harvest(x, KSR, f0_floor=70, f0_ceil=700, frame_period=FRAME * 1000)
    sp = pw.cheaptrick(x, f0, tpos, KSR)
    ap = pw.d4c(x, f0, tpos, KSR)
    nsrc = len(f0)
    t0, t1 = tt[0], tt[-1] + 0.03
    tf = np.arange(t0, t1, FRAME)
    src_t = np.interp(tf, tt, ts)
    fi = np.clip(src_t / FRAME, 0, nsrc - 1)
    i0 = np.floor(fi).astype(int); i1 = np.minimum(i0 + 1, nsrc - 1); fr = (fi - i0)[:, None]
    sp2 = np.exp(np.log(sp[i0] + 1e-12) * (1 - fr) + np.log(sp[i1] + 1e-12) * fr)
    ap2 = ap[i0] * (1 - fr) + ap[i1] * fr
    voiced = (f0[i0] > 0) | (f0[i1] > 0)
    # force voicing through every sung vowel
    for s, p in zip(sylls, plan):
        T = s["notes"][0][0]
        a = np.searchsorted(tf, T); b = np.searchsorted(tf, np.interp(p["src_v1"], ts, tt))
        voiced[a:b] = True
    # ---- melody pitch contour
    allnotes = [n for s in sylls for n in s["notes"]]
    nt = np.array([n[0] for n in allnotes]); nh = np.log([n[2] for n in allnotes])
    k = np.clip(np.searchsorted(nt, tf + 0.02, side="right") - 1, 0, len(nt) - 1)  # change slightly early
    lp = nh[k]
    w = np.hanning(15); w /= w.sum()                                   # ~70 ms portamento
    lp = np.convolve(np.pad(lp, (7, 7), mode="edge"), w, "valid")
    # vibrato on held notes (blooms after ~0.2 s)
    rng = np.random.default_rng(int(t0 * 1000) % 99991)
    vib = np.zeros_like(tf)
    for nt0, nd, _ in allnotes:
        if nd > 0.34:
            m = (tf >= nt0) & (tf < nt0 + nd)
            tl = tf[m] - nt0
            depth = 0.020 * np.clip((tl - 0.18) / 0.25, 0, 1)
            vib[m] = depth * np.sin(2 * np.pi * (5.4 + rng.uniform(-0.3, 0.3)) * tl)
    # keep a little of the natural voice's pitch movement (micro-prosody)
    lsrc = np.where(f0[i0] > 0, np.log(np.maximum(f0[i0], 1)), np.nan)
    ok = ~np.isnan(lsrc)
    micro = np.zeros_like(tf)
    if ok.sum() > 10:
        filled = np.interp(np.arange(len(tf)), np.where(ok)[0], lsrc[ok])
        sm = np.convolve(np.pad(filled, (20, 20), mode="edge"), np.ones(41) / 41, "valid")
        micro = np.clip(0.35 * (filled - sm), -0.03, 0.03)
    drift = 0.003 * np.sin(2 * np.pi * rng.uniform(0.3, 0.7) * tf + rng.uniform(0, 6))
    f0n = np.exp(lp + vib + micro + drift)
    f0n[~voiced] = 0.0
    y = pw.synthesize(np.ascontiguousarray(f0n), np.ascontiguousarray(sp2), np.ascontiguousarray(ap2),
                      KSR, frame_period=FRAME * 1000)
    # unvoiced consonants (s, t, p, k, f...) straight from the natural recording, time-mapped
    if os.environ.get("CONS_SPLICE", "0") == "1":
        ts_samp = np.interp(t0 + np.arange(len(y)) / KSR, tt, ts) * KSR
        orig = np.interp(ts_samp, np.arange(len(x)), x)
        mask = (~voiced).astype(float)
        mask = np.convolve(np.pad(mask, (2, 2), mode="edge"), np.ones(5) / 5, "valid")
        ms = np.interp(np.arange(len(y)) / KSR, np.arange(len(mask)) * FRAME, mask)
        y = ms * orig + (1 - ms) * y
    # gentle phrase shaping: a touch of swell on held notes, soft release
    fade = int(0.02 * KSR)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-int(0.06 * KSR):] *= np.linspace(1, 0, int(0.06 * KSR))
    y = resample_poly(y, 147, 80)                                       # 24 kHz -> 44.1 kHz
    r = np.sqrt(np.convolve(y ** 2, np.ones(2048) / 2048, "same"))
    y *= 0.1 / (np.percentile(r, 85) + 1e-9)                            # even level line to line
    return t0, y


def render_vocals(song, total):
    N = int(total * SR) + SR
    buf = np.zeros(N)
    lines = {}
    for n in song.notes:
        if n["vocal"]:
            lines.setdefault(n["line"], []).append(n)
    keys = sorted(lines, key=lambda k: lines[k][0]["t"])
    for li, key in enumerate(keys):
        notes = lines[key]
        sylls = []
        for n in notes:
            hz = mtof(n["midi"])
            if n["say"] is not None:
                ph = to_kokoro(syllable_ipa(n["word"], n["syl"]))
                sylls.append(dict(ph=ph, notes=[(n["t"], n["dur"], hz)], word_end=(n["syl"] == len(n["word"]) - 1)))
            else:
                sylls[-1]["notes"].append((n["t"], n["dur"], hz))
        nxt = lines[keys[li + 1]][0]["t"] if li + 1 < len(keys) else song.song_end + 2
        t0, y = sing_line(sylls, nxt)
        add(buf, max(0.0, t0), y)
        if li % 10 == 0:
            print(f"  singing line {li + 1}/{len(keys)}", flush=True)
    return buf


# ----------------------------------------------------------------------------- orchestra (General MIDI + FluidSynth)
SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def write_midi(song, path):
    import mido
    TPS = 960                                         # ticks per second (tempo 120, 480 tpb)
    mid = mido.MidiFile(ticks_per_beat=480)
    events = []                                       # (time_s, priority, msg)
    rng = np.random.default_rng(5)

    def note(ch, m, t, d, vel):
        m = int(m + TRANSPOSE)
        if not (0 < m < 128) or d <= 0:
            return
        if ch != 9:                                   # human feel: tiny timing/velocity variation
            t = max(0.0, t + rng.normal(0, 0.007))
            vel = vel + rng.integers(-5, 6)
        events.append((t, 1, mido.Message("note_on", channel=ch, note=m, velocity=int(max(1, min(127, vel))))))
        events.append((t + d, 0, mido.Message("note_off", channel=ch, note=m, velocity=0)))

    PROG = {0: 48, 1: 45, 2: 60, 3: 73, 4: 9, 5: 52, 6: 53, 7: 47, 8: 61, 10: 68, 11: 46, 12: 49,
            13: 14, 14: 42, 15: 48}
    for ch, pg in PROG.items():
        events.append((0.0, -1, mido.Message("program_change", channel=ch, program=pg)))
    for ch, vol in {0: 96, 1: 84, 2: 86, 3: 76, 4: 78, 5: 82, 6: 74, 7: 96, 8: 84, 9: 64, 10: 82, 11: 88, 12: 80,
                    13: 80, 14: 92, 15: 84}.items():
        events.append((0.0, -1, mido.Message("control_change", channel=ch, control=7, value=vol)))
        events.append((0.0, -1, mido.Message("control_change", channel=ch, control=91, value=92)))  # hall reverb
        events.append((0.0, -1, mido.Message("control_change", channel=ch, control=93, value=25)))  # chorus

    def cc(ch, t, ctl, val):
        events.append((max(0.0, t), 0.5, mido.Message("control_change", channel=ch, control=ctl, value=int(val))))
    windows = choose_chords(song)
    tutti_spans = []
    for n in song.notes:
        if n.get("tutti"):
            if tutti_spans and abs(tutti_spans[-1][1] - n["t"]) < 1e-6:
                tutti_spans[-1][1] = n["t"] + n["dur"]
            else:
                tutti_spans.append([n["t"], n["t"] + n["dur"]])
    in_tutti = lambda t: any(a - 1e-6 <= t < b for a, b in tutti_spans)
    five_spans = [(n["t"], n["t"] + n["sdur"]) for n in song.notes if n.get("word") == ("Five",)]

    # merge identical consecutive chords into sustained strings
    prev_voicing = None
    for wi, (pa, pb, name) in enumerate(windows):
        ta, tb = pos_to_time(song, pa), pos_to_time(song, pb)
        if ta >= song.song_end:
            break
        root, pcs = CHORDS[name]
        # strings: 4 voices that move as little as possible from chord to chord (smooth voice leading)
        cands = [m for m in range(53, 74) if m % 12 in pcs]
        if prev_voicing is None:
            voicing = sorted(sorted(cands, key=lambda m: abs(m - 62))[:4])
        else:
            voicing, used = [], set()
            for pv in prev_voicing:
                c = min((m for m in cands if m not in used), key=lambda m: abs(m - pv))
                voicing.append(c); used.add(c)
            if len({m % 12 for m in voicing} & set(pcs[:3])) < 3:      # make sure the chord is complete
                missing = [pc for pc in pcs[:3] if pc not in {m % 12 for m in voicing}]
                for pc in missing:
                    voicing[1] = min((m for m in cands if m % 12 == pc), key=lambda m: abs(m - voicing[1]))
            voicing = sorted(voicing)
        prev_voicing = voicing
        dur = tb - ta + 0.04                                     # legato overlap
        for i, m in enumerate(voicing):
            note(0, m, ta, dur, 60 if i == 0 else 54)
        for m in voicing[-2:]:
            note(12, m + 12, ta, dur, 42)                        # high, airy string layer
        for ch in (0, 12):                                        # gentle swell within each chord
            cc(ch, ta, 11, 86); cc(ch, ta + 0.5 * (tb - ta), 11, 104); cc(ch, tb - 0.02, 11, 92)
        # bass: sustained cellos + light pizzicato oom-pah
        rootm = 41 + ((root - 5) % 12)
        if rootm > 47:
            rootm -= 12
        half = (tb - ta) / 2
        note(14, rootm, ta, dur, 70)
        note(1, rootm, ta, half * 0.8, 68)
        note(1, rootm + (7 if rootm + 7 <= 52 else -5), ta + half, half * 0.8, 56)
        # horns underneath every verse, warmer and louder on the big lines
        if ta >= song.intro_end - 1e-6:
            hv = [m for m in range(50, 64) if m % 12 in pcs][:2]
            for m in hv:
                note(2, m, ta, dur, 74 if in_tutti(ta) else 46)
        if in_tutti(ta) and not any(a - 0.05 <= ta < b for a, b in five_spans):
            note(7, rootm, ta, 0.4, 62)                           # timpani pulse on the big lines
        # soft "ooh" choir throughout the verses, bigger "aah" choir + horns on the big lines
        if ta >= song.intro_end - 1e-6:
            for m in voicing[:3]:
                note(6, m, ta, tb - ta + 0.05, 46)
        if in_tutti(ta) or ta < song.intro_end:
            for m in voicing[:3]:
                note(5, m, ta, tb - ta + 0.05, 64 if ta >= song.intro_end else 0)
    # melody doublings
    for n in song.notes:
        t, d, m = n["t"], n["dur"], n["midi"]
        if not n["vocal"]:                           # instrumental intro: oboe + flute + glockenspiel
            note(10, m, t, d * 0.95, 84)
            note(3, m + 12, t, d * 0.95, 62)
            note(4, m + 12, t, min(d, 0.6), 70)
            continue
        verse = n["verse"]
        if verse >= 2:
            note(3, m + 12, t, d * 0.92, 38 + min(20, verse * 2))        # flute grows through the song
        if verse >= 5:
            note(15, m + 12, t, d * 1.02, 26 + min(16, verse * 2))       # violins softly an octave above her
        if n.get("tutti") and n["word"] != ("Five",) and verse >= 1:
            note(4, m + 12, t, min(d, 0.5), 58)                          # glockenspiel on the last line
    # "Five crying trainees!": brass fanfare + timpani roll
    for a, b in five_spans:
        name = next((w[2] for w in windows if pos_to_time(song, w[0]) <= a < pos_to_time(song, w[1])), "F")
        root, pcs = CHORDS[name]
        for m in [m for m in range(55, 72) if m % 12 in pcs][:3]:
            note(8, m, a, b - a, 92)
        rootm = 41 + ((root - 5) % 12)
        rootm = rootm - 12 if rootm > 47 else rootm
        t, k = a - 0.6, 0
        while t < a:
            note(7, rootm, t, 0.07, 40 + int(50 * (1 - (a - t) / 0.6)))
            t += 0.065
        note(7, rootm, a, 0.6, 110)
    # verse starts: harp sweep + triangle
    for v in song.verses:
        a = v["start"]
        name = next((w[2] for w in windows if pos_to_time(song, w[0]) <= a + 0.01 < pos_to_time(song, w[1])), "F")
        root, pcs = CHORDS["C7"]
        arp = [m for m in range(48, 79) if m % 12 in pcs][:8]
        for i, m in enumerate(arp):
            note(11, m, a - 0.45 + i * 0.05, 1.2, 60 + i * 3)
        note(13, 65, a, 2.5, 74)                                          # church bell
        events.append((a, 1, mido.Message("note_on", channel=9, note=81, velocity=60)))
        events.append((a + 0.3, 0, mido.Message("note_off", channel=9, note=81, velocity=0)))
    # sleigh bells on the eighths through the verses
    t, k = song.verses[0]["start"], 0
    while t < song.song_end - 1.0:
        p = np.interp(t, song.t_arr, song.pos_arr)
        events.append((t, 1, mido.Message("note_on", channel=9, note=83, velocity=48 if k % 2 == 0 else 30)))
        events.append((t + 0.1, 0, mido.Message("note_off", channel=9, note=83, velocity=0)))
        k += 1
        t = pos_to_time(song, p + 1)
    # final chord: everyone
    end = song.song_end
    for ch, vel in [(0, 70), (2, 80), (5, 70), (8, 70), (12, 60)]:
        for m in (53, 57, 60, 65):
            note(ch, m, end - 1.6, 3.6, vel)
    note(1, 41, end - 1.6, 3.0, 90)
    note(7, 41, end - 1.6, 1.5, 110)
    # write sorted events
    events.sort(key=lambda e: (e[0], e[1]))
    tr = mido.MidiTrack(); mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    last = 0
    for t, _, msg in events:
        tick = int(round(max(0.0, t) * TPS))
        tr.append(msg.copy(time=tick - last))
        last = tick
    mid.save(path)


def render_orchestra(song, total):
    mpath = os.path.join(tempfile.gettempdir(), "grant_season_orch.mid")
    wpath = os.path.join(tempfile.gettempdir(), "grant_season_orch.wav")
    write_midi(song, mpath)
    subprocess.run(["fluidsynth", "-ni", "-g", "0.45", "-r", str(SR), "-F", wpath,
                    "-o", "synth.reverb.room-size=0.85", "-o", "synth.reverb.level=0.75", "-o", "synth.reverb.damp=0.4",
                    "-o", "synth.reverb.width=0.9", SF2, mpath], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import soundfile as sf
    y, sr = sf.read(wpath, always_2d=True)
    assert sr == SR
    N = int(total * SR) + SR
    out = np.zeros((N, 2))
    m = min(N, len(y))
    out[:m] = y[:m, :2]
    return out


# ----------------------------------------------------------------------------- mix
def fft_filter(x, lo=None, hi=None):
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
    padded = np.zeros(nb * blk); padded[:len(env)] = env
    pk = padded.reshape(nb, blk).max(1)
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


def reverb(x, rt60=1.8, pre=0.02, seed=11):
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        noise = rng.standard_normal(n)
        ir = fft_filter(noise, lo=200, hi=6000) * np.exp(-6.9 * t / rt60)
        ir = np.concatenate([np.zeros(int(pre * SR)), ir])
        ir /= np.sqrt(np.sum(ir ** 2))
        B = 1 << 17
        nfft = 1 << int(math.ceil(math.log2(B + len(ir) - 1)))
        IR = np.fft.rfft(ir, nfft)
        y = np.zeros(len(x) + len(ir))
        for s0 in range(0, len(x), B):
            seg = x[s0:s0 + B, ch]
            conv = np.fft.irfft(np.fft.rfft(seg, nfft) * IR, nfft)[:len(seg) + len(ir) - 1]
            y[s0:s0 + len(conv)] += conv
        out[:, ch] = y[:len(x)]
    return out


def eq(x, points):
    """Zero-phase EQ: points = [(Hz, dB), ...], interpolated on a log-frequency axis."""
    n = len(x)
    X = np.fft.rfft(x, axis=0)
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    fz, gz = zip(*points)
    g = 10 ** (np.interp(np.log(f), np.log(fz), gz) / 20)
    if X.ndim == 2:
        g = g[:, None]
    return np.fft.irfft(X * g, n, axis=0)


VOCAL_LEVEL, ORCH_LEVEL = 1.0, float(os.environ.get("ORCH_LEVEL", "0.36"))


def render_audio(song):
    total = song.song_end + 4.0
    N = int(total * SR) + SR
    print("  orchestra (FluidSynth)", flush=True)
    orch = render_orchestra(song, total)[:N]
    # orchestra: less low-mid mud, leave room for the voice around 1-4 kHz
    orch = eq(orch, [(20, -12), (50, 1), (90, 2.5), (180, 0), (350, -4), (700, -2), (1500, -3), (3000, -4),
                     (6000, -1), (10000, 0), (20000, 0)])
    cache = os.environ.get("VOCAL_CACHE")
    if cache and os.path.exists(cache):
        voc = np.load(cache)[:N]
    else:
        voc = render_vocals(song, total)[:N]
        if cache:
            np.save(cache, voc)
    voc = fft_filter(voc, lo=100, hi=12000)
    # voice: a little less boxiness, more presence and air
    voc = eq(voc, [(20, 0), (250, -1), (400, -2.5), (900, 0), (2500, 3), (4500, 3), (9000, 1.5), (20000, 0)])
    voc = compress(voc / (np.abs(voc).max() + 1e-9), 0.4, 2.5)
    voc_st = np.stack([voc, voc], 1)
    voc_st = voc_st + 0.16 * reverb(fft_filter(voc_st, lo=300), rt60=1.7)
    mix = voc_st / rms(voc) * VOCAL_LEVEL + orch / rms(orch.mean(1)) * ORCH_LEVEL
    mix /= np.abs(mix).max()
    mix = np.stack([compress(mix[:, 0], 0.35, 3.0, rel=0.25), compress(mix[:, 1], 0.35, 3.0, rel=0.25)], 1)
    mix *= 0.89 / np.abs(mix).max()
    mix = mix[:int(total * SR)]
    fade = int(2.5 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
    out = os.path.join(HERE, "grant_season_song.wav")
    with wave.open(out, "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    return out, total


def add(buf, start, sig):
    i = int(start * SR)
    if i >= len(buf):
        return
    n = min(len(sig), len(buf) - i)
    buf[i:i + n] += sig[:n]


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
    d.rounded_rectangle([24, 82, 836, 698], radius=22, fill=(10, 40, 30), outline=(200, 30, 40), width=4)
    d.rounded_rectangle([852, 82, 1256, 698], radius=22, fill=(10, 40, 30), outline=(60, 120, 80), width=2)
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


ILL_DIR = os.path.join(HERE, "illustrations")
PIC_BOX = (40, 98, 820, 682)        # x0, y0, x1, y1 of the picture area


def load_illustrations():
    """Straightened lab illustrations, one per day (illustrations/dayNN.jpg), lightly trimmed."""
    out = {}
    bw, bh = PIC_BOX[2] - PIC_BOX[0], PIC_BOX[3] - PIC_BOX[1]
    for day in range(1, 13):
        path = os.path.join(ILL_DIR, f"day{day:02d}.jpg")
        if not os.path.exists(path):
            continue
        im = Image.open(path).convert("RGB")
        mx, my = int(im.width * 0.012), int(im.height * 0.012)
        im = im.crop((mx, my, im.width - mx, im.height - my))
        sc = min(bw / im.width, bh / im.height) * 1.06          # 6% headroom for the slow zoom
        out[day] = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    return out


def picture_frame(ill, day, prog):
    """The illustration for `day` at slow-zoom progress prog (0..1), with a white photo border."""
    src = ill[day]
    bw, bh = PIC_BOX[2] - PIC_BOX[0], PIC_BOX[3] - PIC_BOX[1]
    fit = min(bw / (src.width / 1.06), bh / (src.height / 1.06))
    w0, h0 = src.width / 1.06, src.height / 1.06                 # displayed size at zoom 1.0
    z = 1.0 + 0.05 * prog
    cw, ch = w0 / z, h0 / z
    cx, cy = src.width / 2, src.height / 2
    crop = src.crop((int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2)))
    crop = crop.resize((int(w0) - 16, int(h0) - 16), Image.BILINEAR)
    framed = Image.new("RGB", (int(w0), int(h0)), (250, 248, 240))
    framed.paste(crop, (8, 8))
    return framed


def render_video(song, wav, total):
    out = os.path.join(HERE, "grant_season_song.mp4")
    bg = make_background()
    snow = Snow()
    ill = load_illustrations()
    lab = ImageFont.truetype(FONT_B, 22)
    badge_f = ImageFont.truetype(FONT_SERIF, 46)
    title_big = ImageFont.truetype(FONT_SERIF, 72)
    sub_f = ImageFont.truetype(FONT_B, 28)
    finale_f = ImageFont.truetype(FONT_SERIF, 60)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                             "-c:a", "aac", "-b:a", "192k", "-shortest", out], stdin=subprocess.PIPE)
    # collage of all illustrations (intro background + finale)
    collage = Image.new("RGB", (W, H), (8, 30, 22))
    tw_, th_ = 300, 205
    for i, day in enumerate(sorted(ill)):
        th = ill[day].copy(); th.thumbnail((tw_ - 14, th_ - 14))
        cx, cy = 20 + (i % 4) * (tw_ + 10), 60 + (i // 4) * (th_ + 10)
        collage.paste(th, (cx + (tw_ - th.width) // 2, cy + (th_ - th.height) // 2))
    nframes = int(total * FPS)
    layout_cache = {}
    prev_key, cur_key, key_start = None, None, 0.0
    for fi in range(nframes):
        t = fi / FPS
        if t < song.intro_end:
            # title card over a dimmed collage of the lab's illustrations
            im = Image.blend(collage, Image.new("RGB", (W, H), (8, 30, 22)), 0.72)
            d = ImageDraw.Draw(im)
            snow.draw(d, t)
            for i, line in enumerate(["The 12 Days of", "Grant Season"]):
                tw = d.textlength(line, font=title_big)
                d.text(((W - tw) / 2, 230 + i * 95), line, font=title_big, fill=GOLD)
            sub = "a lab-life carol  \u2022  sing along!"
            tw = d.textlength(sub, font=sub_f)
            d.text(((W - tw) / 2, 455), sub, font=sub_f, fill=(235, 240, 235))
            if t < 1.0:
                im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, t)
        else:
            im = bg.copy()
            d = ImageDraw.Draw(im)
            snow.draw(d, t)
            vi = max(i for i, v in enumerate(song.verses) if v["start"] <= t)
            v = song.verses[vi]
            day = v["day"]
            cur_line = 0
            for li, ln in enumerate(v["lines"]):
                if ln["syls"][0][2] <= t:
                    cur_line = li
            ln = v["lines"][cur_line]
            key = ln["emoji"] if ln["emoji"] else day          # the gift being sung right now
            if key != cur_key:
                prev_key, cur_key, key_start = cur_key, key, ln["syls"][0][2]
            # ---- picture: crossfade + slow zoom
            line_dur = max(0.6, (v["lines"][cur_line + 1]["syls"][0][2] if cur_line + 1 < len(v["lines"])
                                 else v["end"]) - key_start)
            prog = min(1.0, (t - key_start) / line_dur)
            if cur_key in ill:
                pic = picture_frame(ill, cur_key, prog)
                fade = min(1.0, (t - key_start) / 0.28)
                if fade < 1.0 and prev_key in ill:
                    old = picture_frame(ill, prev_key, 1.0)
                    base = Image.new("RGB", (PIC_BOX[2] - PIC_BOX[0], PIC_BOX[3] - PIC_BOX[1]), (10, 40, 30))
                    b2 = base.copy()
                    base.paste(old, ((base.width - old.width) // 2, (base.height - old.height) // 2))
                    b2.paste(pic, ((b2.width - pic.width) // 2, (b2.height - pic.height) // 2))
                    im.paste(Image.blend(base, b2, fade), (PIC_BOX[0], PIC_BOX[1]))
                else:
                    im.paste(pic, (PIC_BOX[0] + (PIC_BOX[2] - PIC_BOX[0] - pic.width) // 2,
                                   PIC_BOX[1] + (PIC_BOX[3] - PIC_BOX[1] - pic.height) // 2))
            # ---- day badge
            d.ellipse([34, 92, 144, 202], fill=(200, 30, 40), outline=(255, 215, 120), width=4)
            d.text((89, 122), "DAY", font=lab, fill=(255, 240, 220), anchor="mm")
            d.text((89, 160), str(day), font=badge_f, fill=(255, 255, 255), anchor="mm")
            # ---- lyrics panel
            if vi not in layout_cache:
                n_lines = len(v["lines"])
                fs = 26 if n_lines <= 6 else (23 if n_lines <= 9 else 20)
                font = ImageFont.truetype(FONT_B, fs)
                rows = []
                for li, l in enumerate(v["lines"]):
                    maxw = 360 if l["kind"] == "head" else 330
                    for ri, r in enumerate(wrap_line(l["syls"], font, maxw, d)):
                        rows.append((li, ri, r))
                rh = min(int(fs * 1.5), int(585 / len(rows)))
                y0 = 98 + max(0, (585 - rh * len(rows)) // 2)
                layout_cache[vi] = (font, rows, rh, y0)
            font, rows, rh, y0 = layout_cache[vi]
            for k, (li, ri, r) in enumerate(rows):
                y = y0 + k * rh
                l = v["lines"][li]
                x = 868
                if li == cur_line:
                    d.rounded_rectangle([860, y - 1, 1248, y + rh - 3], radius=8, fill=(30, 85, 55))
                if l["kind"] == "item":
                    if ri == 0:
                        e = emoji_img(EMOJI[l["emoji"]], int(rh * 0.78))
                        im.paste(e, (x, y + (rh - e.height) // 2 - 1), e)
                    x += int(rh * 0.78) + 10
                for disp, sp, st in r:
                    txt = disp + (" " if sp else "")
                    col = GOLD if st <= t else (DIM if li >= cur_line else (150, 175, 160))
                    d.text((x, y + 2), txt, font=font, fill=col)
                    x += d.textlength(txt, font=font)
        if t > song.song_end - 0.4:
            # finale: all twelve illustrations + a send-off
            a = min(1.0, (t - song.song_end + 0.4) / 1.2)
            ov = collage.copy()
            od = ImageDraw.Draw(ov)
            msg = "Good luck with your submission!"
            tw = od.textlength(msg, font=finale_f)
            od.rounded_rectangle([(W - tw) / 2 - 40, 305, (W + tw) / 2 + 40, 415], radius=24, fill=(8, 30, 22),
                                 outline=GOLD, width=3)
            od.text(((W - tw) / 2, 322), msg, font=finale_f, fill=GOLD)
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
