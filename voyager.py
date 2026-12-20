"""Voyager - an upbeat-but-slow chiptune adventure (space meets forest).

Everything is made from math: pulse, triangle and noise "chips", plus a soft
piano, bells, echo, bitcrush, stereo and reverb. Run:  python3 voyager.py
Output: voyager.wav (44.1 kHz, 16-bit, stereo)
"""
import re
import wave
import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100
BPM = 90
BEAT = 60.0 / BPM
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- note helpers
NOTE = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def midi(name):
    m = re.match(r'([A-G])([#b]?)(-?\d)', name)
    pc = NOTE[m.group(1)] + {'#': 1, 'b': -1, '': 0}[m.group(2)]
    return 12 * (int(m.group(3)) + 1) + pc


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def parse(s, expect=None):
    """'^B4:1 D5:1.5 R:1 D6:3v' -> [(beat, midi, dur, flags)].  ^ = scoop up, v = fall off."""
    out, t = [], 0.0
    for tok in s.split():
        name, d = tok.split(':')
        fl = ''
        if d.endswith('v'):
            fl += 'v'
            d = d[:-1]
        d = float(d)
        if name != 'R':
            if name.startswith('^'):
                fl += '^'
                name = name[1:]
            out.append((t, midi(name), d, fl))
        t += d
    if expect is not None:
        assert abs(t - expect) < 1e-9, (s, t)
    return out


# ---------------------------------------------------------------- music (in D major)
VERSE_LEAD = ("R:1 F#5:1 A5:1 F#5:1  E5:2 C#5:1 E5:1  D5:1 F#5:1 B5:2  A5:1.5 G5:0.5 F#5:2  "
              "R:1 F#5:1 A5:1 D6:1  C#6:2 B5:1 A5:1  B5:1 A5:1 G5:1 F#5:1  ^G5:2 Bb5:1 A5:1")
CHORUS_LEAD = ("^B4:1 D5:1 G5:1.5 F#5:0.5  A5:2 F#5:1 D5:1  E5:1 A5:1 C#6:1.5 B5:0.5  A5:2 F#5:1 B5:1  "
               "^B5:1 G5:1 D6:1.5 B5:0.5  A5:1 F#5:1 D5:1 F#5:1  E5:1 A5:1 C#6:1 E6:1  D6:3v R:1")
CHORUS_LEAD_B = CHORUS_LEAD.replace("D6:3v R:1", "D6:1 A5:1 F#5:1 D5:1")  # leads into the bridge
BRIDGE_LEAD = ("B4:1.5 D5:0.5 ^F#5:2  G5:1 F#5:1 D5:2  A4:1 D5:1 ^F#5:2  E5:2 C#5:1.5 E5:0.5  "
               "B4:1.5 D5:0.5 F#5:1 A5:1  ^B5:2 A5:1 G5:1  Bb5:2 G5:1 D5:1  D5:1 F5:1 B5:1 D6:1")
VERSE_COUNTER = ("A4:2 D5:2  C#5:2 A4:2  B4:2 D5:2  B4:2 G4:2  A4:2 F#4:2  E4:2 A4:2  D5:2 B4:2  D5:2 Bb4:2")
INTRO_PIANO = [  # (beat, note, beats, softness)
    (0, 'D5', 3, .8), (3, 'A4', 1, .6),
    (4, 'B4', 2, .7), (6, 'F#5', 2, .75),
    (8, 'E5', 3, .8), (11, 'C#5', 1, .6),
    (12, 'A4', 3, .85),
]
INTRO_PIANO_LEFT = [(0, 'D3'), (4, 'B2'), (8, 'G2'), (12, 'A2')]
for s in (VERSE_LEAD, CHORUS_LEAD, CHORUS_LEAD_B, BRIDGE_LEAD, VERSE_COUNTER):
    parse(s, 32)

PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
VERSE_CH = [('D', 'M'), ('A', 'M'), ('B', 'm'), ('G', 'M'), ('D', 'M'), ('A', 'M'), ('G', 'M'), ('G', 'm')]
CHORUS_CH = [('G', 'M'), ('D', 'M'), ('A', 'M'), ('B', 'm'), ('G', 'M'), ('D', 'M'), ('A', 'M'), ('D', 'M')]
BRIDGE_CH = [('B', 'm'), ('G', 'M'), ('D', 'M'), ('A', 'M'), ('B', 'm'), ('G', 'M'), ('G', 'm'), ('G', '7')]
QUAL = {'M': [0, 4, 7], 'm': [0, 3, 7], '7': [0, 4, 7, 10]}


def chord(ch, tr=0):
    """-> (root midi in octave 2, intervals)"""
    return 36 + PC[ch[0]] + tr, QUAL[ch[1]]


# ---------------------------------------------------------------- timeline (in beats)
T_INTRO, T_V1, T_C1, T_V2, T_C2, T_BR, T_FIN, T_OUT = 0, 16, 48, 80, 112, 144, 176, 208
OUT_SEC = T_OUT * BEAT
CHORD_LEN, HUM_AT, HUM_LEN, TAIL = 8.5, 6.2, 6.9, 3.6
TOTAL = OUT_SEC + HUM_AT + HUM_LEN + TAIL
N = int(TOTAL * SR)


class Track:
    def __init__(self):
        self.L = np.zeros(N)
        self.R = np.zeros(N)

    def add(self, t0, x, pan=0.0):
        i = int(round(t0 * SR))
        j = min(N, i + len(x))
        if j <= i:
            return
        x = x[:j - i]
        a = (pan + 1) * np.pi / 4
        self.L[i:j] += x * np.cos(a)
        self.R[i:j] += x * np.sin(a)

    def mono(self):
        return (self.L + self.R) * 0.5


tracks = {k: Track() for k in
          ['lead', 'tri', 'counter', 'arp', 'bell', 'bass', 'sqbass', 'drums', 'piano', 'outro']}


# ---------------------------------------------------------------- synth voices
def adsr(ng, nr, a=0.004, d=0.1, s=0.7):
    t = np.arange(ng) / SR
    e = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4) * 3))
    if nr > 0:
        last = e[-1] if ng else 0.0
        e = np.concatenate([e, last * np.linspace(1, 0, nr) ** 2])
    return e


def chip(m, dur, kind='pulse', duty=0.5, vol=0.3, flags='', pwm=None, rel=0.05, a=0.004, d=0.12, s=0.7,
         vibrato=True):
    ng, nr = int(dur * SR), int(rel * SR)
    n = ng + nr
    t = np.arange(n) / SR
    semis = np.zeros(n)
    if vibrato and dur >= 0.8:                      # wobbly long notes
        semis += 0.25 * np.clip((t - 0.25) / 0.35, 0, 1) * np.sin(2 * np.pi * 5.6 * t)
    if '^' in flags:                                # "bwoop" swoop up into the note
        semis += -3.0 * np.clip(1 - t / 0.09, 0, 1)
    if 'v' in flags:                                # drop off at the end
        semis += -3.0 * np.clip((t - (dur - 0.2)) / 0.2, 0, 1)
    ph = (np.cumsum(hz(m) * 2 ** (semis / 12)) / SR) % 1.0
    if kind == 'pulse':
        dd = duty if pwm is None else duty + pwm[0] * np.sin(2 * np.pi * pwm[1] * t)
        w = np.where(ph < dd, 1.0, -1.0)
        w = 0.5 * (w + np.concatenate([[w[0]], w[:-1]]))          # tiny smoothing
    else:                                           # 5-bit triangle, like the old chips
        w = 4 * np.abs(ph - 0.5) - 1
        w = np.round(w * 15) / 15
    return w * adsr(ng, nr, a, d, s) * vol


def noise(n, hold=2):
    x = rng.uniform(-1, 1, n // hold + 2)
    return np.repeat(x, hold)[:n]


def kick():
    t = np.arange(int(0.22 * SR)) / SR
    f = 42 + 120 * np.exp(-t * 38)
    w = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 16)
    w += 0.3 * noise(len(t), 1) * np.exp(-t * 400)
    return np.round(w * 24) / 24 * 0.9


def snare():
    t = np.arange(int(0.2 * SR)) / SR
    w = noise(len(t), 2) * np.exp(-t * 24) * 0.7 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 32) * 0.5
    return np.round(w * 20) / 20


def hat(open_=False):
    n = int((0.28 if open_ else 0.05) * SR)
    t = np.arange(n) / SR
    w = np.diff(noise(n + 1, 1)) * np.exp(-t * (14 if open_ else 110))
    return w * 0.5


def crash():
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    return np.diff(noise(n + 1, 1)) * np.exp(-t * 3.2) * 0.45


KICK, SNARE, HATC, HATO, CRASH = kick(), snare(), hat(), hat(True), crash()


def bell(m, vol=0.12, ring=1.3):
    n = int(ring * SR)
    t = np.arange(n) / SR
    f = hz(m)
    w = (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 7)
         + 0.2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 14))
    return w * np.exp(-t * 3.6) * np.minimum(1, t / 0.002) * vol


def piano(m, dur, vel):
    n = int((dur + 3.0) * SR)
    t = np.arange(n) / SR
    f = hz(m)
    sc = (f / 262) ** 0.4
    w = np.zeros(n)
    for h, (amp, dec) in enumerate([(1, 1.2), (.55, 1.7), (.3, 2.5), (.18, 3.3), (.1, 4.4), (.05, 6)], 1):
        fh = f * h * np.sqrt(1 + 0.0004 * h * h)
        w += amp * np.exp(-t * dec * sc) * (np.sin(2 * np.pi * fh * t) + 0.6 * np.sin(2 * np.pi * (fh + 0.35) * t))
    w *= np.minimum(1, t / 0.004)
    w += 0.15 * noise(n, 3) * np.exp(-t * 90)                          # soft hammer
    w *= np.where(t > dur, np.exp(-(t - dur) * 4.5), 1.0)              # key release
    return w * vel * 0.16


# ---------------------------------------------------------------- INTRO: one soft piano
for b, nm, d, v in INTRO_PIANO:
    tracks['piano'].add((T_INTRO + b) * BEAT, piano(midi(nm), d * BEAT, v), 0.05)
for b, nm in INTRO_PIANO_LEFT:
    tracks['piano'].add((T_INTRO + b) * BEAT, piano(midi(nm), 3.6 * BEAT, 0.7), -0.1)


# ---------------------------------------------------------------- section helpers
def lead_line(start, mel, tr, *, duty, pwm, vol, tri_vol, bell_vol=0.0):
    for b, m, d, fl in parse(mel):
        t0 = (start + b) * BEAT
        dur = d * BEAT * (0.97 if d >= 1 else 0.9)
        tracks['lead'].add(t0, chip(m + tr, dur, 'pulse', duty, vol, fl, pwm), -0.08)
        tracks['tri'].add(t0, chip(m + tr - 12, dur, 'tri', vol=tri_vol, flags=fl, rel=0.06, s=0.85), 0.0)
        if bell_vol:
            tracks['bell'].add(t0, bell(m + tr + 12, bell_vol), 0.3)


def counter_line(start, mel, tr, vol=0.07):
    for b, m, d, fl in parse(mel):
        t0 = (start + b) * BEAT
        tracks['counter'].add(t0, chip(m + tr, d * BEAT * 0.98, 'pulse', 0.25, vol, fl, (0.08, 0.4), s=0.8), 0.55)


def pad_counter(start, chords, tr, vol=0.055):
    for i, ch in enumerate(chords):
        root, iv = chord(ch, tr)
        for k, (iv_i, off) in enumerate([(1, 0), (2, 2)]):
            m = root + 24 + iv[iv_i] + (12 if k else 0)
            tracks['counter'].add((start + i * 4 + off) * BEAT,
                                  chip(m, 2 * BEAT * 0.98, 'pulse', 0.25, vol, '', (0.08, 0.5)), 0.5)


def bass_line(start, chords, tr, square=False):
    for i, ch in enumerate(chords):
        root, iv = chord(ch, tr)
        b0 = start + i * 4
        for off, semi, ln in [(0, 0, .9), (1.5, 12, .4), (2, 0, .9), (3, 7, .45), (3.5, 12, .45)]:
            tracks['bass'].add((b0 + off) * BEAT,
                               chip(root + semi, ln * BEAT, 'tri', vol=0.5, rel=0.03, s=0.9, vibrato=False), 0)
        if square:
            for off in (0.5, 2.5):
                tracks['sqbass'].add((b0 + off) * BEAT,
                                     chip(root + 12, 0.28 * BEAT, 'pulse', 0.25, 0.10, '', None, rel=0.02, d=0.05, s=0.3,
                                          vibrato=False), 0)


def arps(start, chords, tr, octv=24, vol=0.08, bars=8):
    for i, ch in enumerate(chords[:bars]):
        root, iv = chord(ch, tr)
        tones = [root + octv + x for x in iv] + [root + octv + 12]
        seq = [0, 1, 2, 3, 2, 1] * 3
        for k in range(16):
            tn = tones[seq[k] % len(tones)]
            b = start + i * 4 + k * 0.25
            pan = 0.6 * np.sin(2 * np.pi * b / 8)
            tracks['arp'].add(b * BEAT, chip(tn, 0.2 * BEAT, 'pulse', 0.125, vol, '', None, rel=0.02, d=0.05, s=0.25,
                                             vibrato=False), pan)


def sparkle(start, chords, tr, vol=0.08):
    for i, ch in enumerate(chords):
        root, iv = chord(ch, tr)
        tones = [root + 48 + x for x in iv] + [root + 60]
        for k, off in enumerate([0.5, 1.5, 2.5, 3.5]):
            b = start + i * 4 + off
            tracks['bell'].add(b * BEAT, bell(tones[(i + k * 2) % len(tones)], vol), -0.5 if k % 2 else 0.5)


def drums(start, mode, bars=8, fill=True, crash_first=False):
    for bar in range(bars):
        b0 = start + bar * 4
        is_fill = fill and bar == bars - 1
        if mode == 'light':
            kicks, snares = [0, 2], [3] if not is_fill else []
            hats = [(0.5, .5), (1.5, .5), (2.5, .5), (3.5, .5)]
        elif mode == 'full':
            kicks = [0, 1.5, 2.5] if bar % 2 == 0 else [0, 1.5, 2.5, 3.75]
            snares = [1, 3] if not is_fill else [1]
            hats = [(x * 0.5, 0.45 if x % 2 == 0 else 0.7) for x in range(8)]
        else:  # bridge
            kicks = [0, 1, 2, 3]
            snares = [1, 3] if 4 <= bar < 7 else []
            hats = [(x * 0.5, 0.35 if x % 2 == 0 else 0.55) for x in range(8)] if bar >= 2 else []
            is_fill = bar == 7
        for kb in kicks:
            tracks['drums'].add((b0 + kb) * BEAT, KICK * 0.85, 0)
        for sb in snares:
            tracks['drums'].add((b0 + sb) * BEAT, SNARE * (0.45 if mode == 'light' else 0.6), 0.1)
        for hb, hv in hats:
            tracks['drums'].add((b0 + hb) * BEAT, HATC * hv * (0.6 if mode == 'light' else 1), 0.35)
        if mode == 'full' and not is_fill:
            tracks['drums'].add((b0 + 3.5) * BEAT, HATO * 0.5, -0.3)
        if is_fill:
            for k in range(4 if mode != 'bridge' else 8):
                step = 0.25 if mode != 'bridge' else 0.125
                tracks['drums'].add((b0 + (3 if mode != 'bridge' else 2) + k * step) * BEAT,
                                    SNARE * (0.35 + 0.18 * k), 0.0)
            tracks['drums'].add((b0 + 3) * BEAT, KICK * 0.8, 0)
    if crash_first:
        tracks['drums'].add(start * BEAT, CRASH, 0.0)
        tracks['drums'].add(start * BEAT, KICK, 0.0)


# ---------------------------------------------------------------- VERSE 1  (calm, a little space)
lead_line(T_V1, VERSE_LEAD, 0, duty=0.25, pwm=(0.10, 0.7), vol=0.20, tri_vol=0.10)
bass_line(T_V1, VERSE_CH, 0)
drums(T_V1, 'light', crash_first=True)

# ---------------------------------------------------------------- CHORUS 1  (the big hook)
lead_line(T_C1, CHORUS_LEAD, 0, duty=0.5, pwm=(0.12, 0.5), vol=0.22, tri_vol=0.17, bell_vol=0.0)
bass_line(T_C1, CHORUS_CH, 0, square=True)
drums(T_C1, 'full', crash_first=True)
arps(T_C1, CHORUS_CH, 0, octv=24, vol=0.07)
sparkle(T_C1, CHORUS_CH, 0, 0.06)

# ---------------------------------------------------------------- VERSE 2  (the dancing counter-tune joins)
lead_line(T_V2, VERSE_LEAD, 0, duty=0.25, pwm=(0.10, 0.7), vol=0.20, tri_vol=0.12)
counter_line(T_V2, VERSE_COUNTER, 0)
bass_line(T_V2, VERSE_CH, 0, square=True)
drums(T_V2, 'full', crash_first=True)
arps(T_V2, VERSE_CH, 0, octv=24, vol=0.05)

# ---------------------------------------------------------------- CHORUS 2  (bells double the hook)
lead_line(T_C2, CHORUS_LEAD_B, 0, duty=0.5, pwm=(0.12, 0.5), vol=0.22, tri_vol=0.18, bell_vol=0.07)
pad_counter(T_C2, CHORUS_CH, 0)
bass_line(T_C2, CHORUS_CH, 0, square=True)
drums(T_C2, 'full', crash_first=True)
arps(T_C2, CHORUS_CH, 0, octv=24, vol=0.07)
sparkle(T_C2, CHORUS_CH, 0, 0.06)

# ---------------------------------------------------------------- BRIDGE  (the twist: crunchy, swoopy)
lead_line(T_BR, BRIDGE_LEAD, 0, duty=0.125, pwm=(0.04, 0.9), vol=0.2, tri_vol=0.14)
bass_line(T_BR, BRIDGE_CH, 0)
drums(T_BR, 'bridge', crash_first=True)
arps(T_BR, BRIDGE_CH, 0, octv=36, vol=0.07)
counter_line(T_BR + 16, "F#4:2 A4:2  G4:2 B4:2  F#4:2 A4:2  E4:2 Bb4:2", 0, 0.06)

# ---------------------------------------------------------------- FINAL CHORUS (drops a whole step: D -> C, G7 pulls into it)
KEY = -2
lead_line(T_FIN, CHORUS_LEAD, KEY, duty=0.5, pwm=(0.12, 0.5), vol=0.23, tri_vol=0.19, bell_vol=0.09)
pad_counter(T_FIN, CHORUS_CH, KEY, 0.06)
bass_line(T_FIN, CHORUS_CH, KEY, square=True)
drums(T_FIN, 'full', crash_first=True, fill=False)
arps(T_FIN, CHORUS_CH, KEY, octv=36, vol=0.06)
sparkle(T_FIN, CHORUS_CH, KEY, 0.08)

# ---------------------------------------------------------------- OUTRO: rising final chord -> fade -> long hum
t0 = OUT_SEC
nC = int(CHORD_LEN * SR)
tt = np.arange(nC) / SR
rise = 5.0 * np.clip(tt / 6.0, 0, 1) ** 1.6                      # chord climbs ~5 semitones
vibr = 0.12 * np.clip(tt / 1.5, 0, 1) * np.sin(2 * np.pi * 5.2 * tt)
env = (0.35 + 0.65 * np.exp(-tt * 1.6)) * np.exp(-tt * 0.22) * np.clip((CHORD_LEN - tt) / 3.0, 0, 1) ** 1.5
env *= np.minimum(1, tt / 0.003)
chord_w = np.zeros(nC)
for k, m in enumerate([60, 64, 67, 72]):
    ph = (np.cumsum(hz(m) * 2 ** ((rise + vibr) / 12)) / SR) % 1
    p = np.where(ph < 0.25, 1.0, -1.0)
    tr_ = np.round((4 * np.abs(ph - 0.5) - 1) * 15) / 15
    chord_w += 0.10 * p + 0.16 * tr_
tracks['outro'].add(t0, chord_w * env, 0.0)
tracks['outro'].add(t0, chip(36, 4.5, 'tri', vol=0.5, rel=0.5, d=1.5, s=0.2, vibrato=False), 0)
tracks['drums'].add(t0, CRASH * 1.0, 0)
tracks['drums'].add(t0, KICK, 0)
for k, m in enumerate([84, 88, 91, 96, 100, 103]):                # sparkles climbing while it fades
    tracks['bell'].add(t0 + 2.4 + k * 0.55, bell(m, 0.10, 2.0), -0.6 if k % 2 else 0.6)

# the hum: soft, wobbly, low
hn = int(HUM_LEN * SR)
th = np.arange(hn) / SR
hum = np.zeros(hn)
for m, g in [(48, 1.0), (55, 0.55), (64, 0.18)]:
    f = hz(m) * (1 + 0.004 * np.clip(th / 1.5, 0, 1) * np.sin(2 * np.pi * 4.6 * th))
    p = np.cumsum(f) / SR
    for h, a in [(1, 1), (2, .5), (3, .16), (4, .06)]:
        hum += g * a * np.sin(2 * np.pi * h * p)
hum *= np.clip(th / 1.8, 0, 1) * np.clip((HUM_LEN - th) / 3.2, 0, 1) ** 1.4 * 0.11
breath = lfilter([0.02], [1, -0.98], noise(hn, 1)) * 0.5
hum += breath * np.clip(th / 1.8, 0, 1) * np.clip((HUM_LEN - th) / 3.2, 0, 1)
tracks['outro'].add(t0 + HUM_AT, hum, 0.0)

# ---------------------------------------------------------------- effects
def crush(x, div, bits):
    y = np.repeat(x[::div], div)[:len(x)]
    q = 2 ** (bits - 1) / 0.4
    return np.round(y * q) / q


def crush_region(tr, b_start, b_end, div, bits, wet=0.85):
    i, j = int(b_start * BEAT * SR), int(b_end * BEAT * SR)
    for ch in (tr.L, tr.R):
        ch[i:j] = (1 - wet) * ch[i:j] + wet * crush(ch[i:j], div, bits)


for name in ('lead', 'tri', 'arp', 'counter'):                      # bitcrush the whole twist, harder at the end
    crush_region(tracks[name], T_BR, T_BR + 16, 3, 5)
    crush_region(tracks[name], T_BR + 16, T_BR + 32, 5, 4)

# bouncy ping-pong echo on the lead + bells (dotted eighth)
echo = Track()
for src, g0 in (('lead', 1.0), ('bell', 0.7)):
    mono = tracks[src].mono() * g0
    for k, g in enumerate([0.42, 0.26, 0.16, 0.10, 0.06], 1):
        d = int(0.75 * BEAT * SR * k)
        a = (( -0.65 if k % 2 else 0.65) + 1) * np.pi / 4
        echo.L[d:] += mono[:N - d] * g * np.cos(a)
        echo.R[d:] += mono[:N - d] * g * np.sin(a)
tracks['echo'] = echo


# reverb: a long, soft, dark room (made from decaying noise)
def make_ir(sec=3.4):
    n = int(sec * SR)
    t = np.arange(n) / SR
    ir = np.zeros((2, n))
    for c in range(2):
        x = np.random.default_rng(11 + c).standard_normal(n) * np.exp(-t * 2.1)
        x = lfilter([0.35], [1, -0.65], x)
        x[:int(0.018 * SR)] = 0
        ir[c] = x / np.sqrt(np.sum(x ** 2))
    return ir


IR = make_ir()
SEND = {'lead': .10, 'tri': .06, 'counter': .14, 'arp': .08, 'bell': .30, 'echo': .12, 'drums': .05,
        'piano': .55, 'outro': .65, 'bass': 0.0, 'sqbass': 0.0}
bus_l = np.zeros(N)
bus_r = np.zeros(N)
for k, s in SEND.items():
    bus_l += tracks[k].L * s
    bus_r += tracks[k].R * s
wet_l = fftconvolve(bus_l, IR[0])[:N]
wet_r = fftconvolve(bus_r, IR[1])[:N]

# ---------------------------------------------------------------- mix
GAIN = {'lead': 1.0, 'tri': 1.0, 'counter': 1.0, 'arp': 1.0, 'bell': 1.0, 'bass': 1.0, 'sqbass': 1.0,
        'drums': 0.9, 'piano': 1.0, 'outro': 1.0, 'echo': 1.0}
L = sum(tracks[k].L * g for k, g in GAIN.items()) + wet_l * 0.9
R = sum(tracks[k].R * g for k, g in GAIN.items()) + wet_r * 0.9
mix = np.stack([L, R])
mix -= mix.mean(axis=1, keepdims=True)
mix = np.tanh(mix * 1.25) / np.tanh(1.25)                          # gentle glue / limiter
mix *= 0.93 / np.abs(mix).max()
f_in, f_out = int(0.02 * SR), int(0.4 * SR)
mix[:, :f_in] *= np.linspace(0, 1, f_in)
mix[:, -f_out:] *= np.linspace(1, 0, f_out)

pcm = (mix.T * 32767).astype('<i2')
with wave.open('voyager.wav', 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"wrote voyager.wav  {N / SR:.1f}s  peak={np.abs(mix).max():.2f}")
