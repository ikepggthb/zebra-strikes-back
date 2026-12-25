#!/usr/bin/env python3
"""
Automated duplicate-opening match harness:
Compare Zebra Strikes Back configs against each other or against Edax 4.7.
"""
import random
import re
import subprocess
import sys
import time

EDAX_BIN = "/home/antigravity/refs/edax-reversi/bin/lEdax-x86-64-v3"
EDAX_CWD = "/home/antigravity/refs/edax-reversi/bin"
MOVE_RE = re.compile(r"Edax plays\s+([A-Ha-h][1-8]|PS|PA|ps|pa|pass|PASS)")

def get_moves_py(P, O):
    empty = ~(P | O) & ((1 << 64) - 1)
    moves = 0
    for shift, mask in ((1, 0x7e7e7e7e7e7e7e7e), (8, 0x00ffffffffffff00),
                        (7, 0x007e7e7e7e7e7e00), (9, 0x007e7e7e7e7e7e00)):
        mO = O & mask
        f = mO & ((P << shift) & ((1 << 64) - 1))
        for _ in range(5): f |= mO & ((f << shift) & ((1 << 64) - 1))
        moves |= (f << shift) & empty
        f = mO & (P >> shift)
        for _ in range(5): f |= mO & (f >> shift)
        moves |= (f >> shift) & empty
    return moves

def flip_py(sq, P, O):
    r0, c0 = sq >> 3, sq & 7
    flips = 0
    for dr, dc in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        cand = 0
        r, c = r0 + dr, c0 + dc
        while 0 <= r < 8 and 0 <= c < 8:
            bit = 1 << ((r << 3) | c)
            if O & bit: cand |= bit
            elif P & bit: flips |= cand; break
            else: break
            r += dr; c += dc
    return flips

def sq_to_str(sq): return chr(ord('a') + (sq & 7)) + str((sq >> 3) + 1)
def str_to_sq(s): s = s.lower(); return ((int(s[1]) - 1) << 3) | (ord(s[0]) - ord('a'))

class ZsbPlayer:
    def __init__(self, args):
        self.proc = subprocess.Popen(
            ["./zebra-sb", "--play"] + args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
    def new_game(self, opening):
        self.proc.stdin.write("new\n"); self.proc.stdin.flush(); self.proc.stdout.readline()
        for m in opening:
            self.play(m)
    def play(self, mv):
        self.proc.stdin.write(f"move {mv}\n"); self.proc.stdin.flush(); self.proc.stdout.readline()
    def go(self):
        self.proc.stdin.write("go\n"); self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        return line.split()[0].lower() if line else "pass"
    def close(self):
        try: self.proc.stdin.write("quit\n"); self.proc.stdin.flush(); self.proc.wait(timeout=2)
        except Exception: self.proc.kill()

class EdaxPlayer:
    def __init__(self, level=4):
        self.proc = subprocess.Popen(
            [EDAX_BIN, "-l", str(level), "-book-usage", "off", "-n", "1", "-h", "14"],
            cwd=EDAX_CWD,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
    def new_game(self, opening):
        self.proc.stdin.write("init\n")
        if opening:
            self.proc.stdin.write("play " + "".join(opening) + "\n")
        self.proc.stdin.flush()
    def play(self, mv):
        if mv.lower() in ("pa", "ps", "pass"):
            return
        self.proc.stdin.write(f"play {mv}\n"); self.proc.stdin.flush()
    def go(self):
        self.proc.stdin.write("go\n"); self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line: return "pass"
            m = MOVE_RE.search(line)
            if m:
                mv = m.group(1).lower()
                return "pa" if mv in ("ps", "pa", "pass") else mv
    def close(self):
        try: self.proc.stdin.write("quit\n"); self.proc.stdin.flush(); self.proc.wait(timeout=2)
        except Exception: self.proc.kill()

def gen_opening(rng, plies=8):
    P = (1 << 28) | (1 << 35)
    O = (1 << 27) | (1 << 36)
    moves = []
    for _ in range(plies):
        legal = get_moves_py(P, O)
        if not legal:
            break
        sq = rng.choice([i for i in range(64) if (legal >> i) & 1])
        fl = flip_py(sq, P, O)
        P, O = O ^ fl, P | fl | (1 << sq)
        moves.append(sq_to_str(sq))
    return moves

def play_one(p_black, p_white, opening):
    P = (1 << 28) | (1 << 35)
    O = (1 << 27) | (1 << 36)
    stm = 0
    for mv in opening:
        sq = str_to_sq(mv)
        fl = flip_py(sq, P, O)
        P, O = O ^ fl, P | fl | (1 << sq)
        stm ^= 1
    p_black.new_game(opening)
    p_white.new_game(opening)
    passes = 0
    while passes < 2:
        legal = get_moves_py(P, O)
        if not legal:
            passes += 1
            P, O = O, P
            p_black.play("pa"); p_white.play("pa")
            stm ^= 1
            continue
        passes = 0
        cur = p_black if stm == 0 else p_white
        opp = p_white if stm == 0 else p_black
        mv = cur.go()
        if mv in ("pa", "ps", "pass"):
            break
        sq = str_to_sq(mv)
        if not ((legal >> sq) & 1):
            break
        fl = flip_py(sq, P, O)
        P, O = O ^ fl, P | fl | (1 << sq)
        cur.play(mv); opp.play(mv)
        stm ^= 1
    black = P if stm == 0 else O
    white = O if stm == 0 else P
    return black.bit_count() - white.bit_count()

def run_match(label, p1, p2, n_pairs=10, seed=42):
    rng = random.Random(seed)
    w = d = l = 0
    total_diff = 0
    t0 = time.time()
    for i in range(n_pairs):
        op = gen_opening(rng, 8)
        # Game A: p1 is Black
        diff_a = play_one(p1, p2, op)
        total_diff += diff_a
        if diff_a > 0: w += 1
        elif diff_a < 0: l += 1
        else: d += 1
        # Game B: p1 is White
        diff_b = -play_one(p2, p1, op)
        total_diff += diff_b
        if diff_b > 0: w += 1
        elif diff_b < 0: l += 1
        else: d += 1
    n = 2 * n_pairs
    print(f"[{label}] {n} games ({time.time()-t0:.1f}s): W={w} D={d} L={l}  score={100*(w+0.5*d)/n:.1f}%  avg_diff={total_diff/n:+.2f}")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "modes"
    if mode == "modes":
        p_lin = ZsbPlayer(["--eval-mode", "linear", "-d", "6", "-s", "2", "-e", "14"])
        p_fm  = ZsbPlayer(["--eval-mode", "fm",     "-d", "6", "-s", "2", "-e", "14"])
        p_mlp = ZsbPlayer(["--eval-mode", "mlp",    "-d", "6", "-s", "2", "-e", "14"])
        run_match("Z-Embed MLP vs Linear (d=6)", p_mlp, p_lin, n_pairs=15)
        run_match("Z-Embed FM vs Linear (d=6)",  p_fm,  p_lin, n_pairs=15)
        run_match("Z-Embed MLP vs FM (d=6)",     p_mlp, p_fm,  n_pairs=15)
        p_lin.close(); p_fm.close(); p_mlp.close()
    elif mode == "edax":
        edax_lvl = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        zsb_d    = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        p_zsb = ZsbPlayer(["-d", str(zsb_d), "-s", "2", "-e", "16", "-t", "1"])
        p_edx = EdaxPlayer(level=edax_lvl)
        run_match(f"ZSB(d={zsb_d}) vs Edax(l={edax_lvl})", p_zsb, p_edx, n_pairs=10)
        p_zsb.close(); p_edx.close()
