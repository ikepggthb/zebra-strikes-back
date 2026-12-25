#!/usr/bin/env python3
"""
Generate diverse Othello games using 4 parallel Edax workers
for training Zebra Strikes Back's pattern & Z-Embed evaluation models.
Only move transcripts are saved; weights are trained from scratch in C.
"""
import concurrent.futures
import os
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
        for _ in range(5):
            f |= mO & ((f << shift) & ((1 << 64) - 1))
        moves |= (f << shift) & empty

        f = mO & (P >> shift)
        for _ in range(5):
            f |= mO & (f >> shift)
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
            if O & bit:
                cand |= bit
            elif P & bit:
                flips |= cand
                break
            else:
                break
            r += dr
            c += dc
    return flips

def sq_to_str(sq):
    return chr(ord('a') + (sq & 7)) + str((sq >> 3) + 1)

def str_to_sq(s):
    s = s.lower()
    return ((int(s[1]) - 1) << 3) | (ord(s[0]) - ord('a'))

def play_diverse_worker(args):
    worker_id, num_games, level, seed = args
    rng = random.Random(seed)
    proc = subprocess.Popen(
        [EDAX_BIN, "-l", str(level), "-book-usage", "off", "-n", "1", "-h", "14"],
        cwd=EDAX_CWD,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    def read_edax_move():
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            m = MOVE_RE.search(line)
            if m:
                mv = m.group(1).lower()
                if mv in ("ps", "pa", "pass"):
                    return "pass"
                return mv

    games = []
    for g in range(num_games):
        P = (1 << 28) | (1 << 35)
        O = (1 << 27) | (1 << 36)
        moves = []
        rand_plies = rng.randint(6, 16)
        passes = 0

        # Build random opening string and send in one shot via "init" + "play ..."
        send("init")
        for ply in range(rand_plies):
            legal = get_moves_py(P, O)
            if not legal:
                passes += 1
                if passes >= 2:
                    break
                P, O = O, P
                continue
            passes = 0
            sqs = [i for i in range(64) if (legal >> i) & 1]
            sq = rng.choice(sqs)
            ms = sq_to_str(sq)
            fl = flip_py(sq, P, O)
            P, O = O ^ fl, P | fl | (1 << sq)
            moves.append(ms)

        if moves:
            send("play " + "".join(moves))

        # Play out the rest of the game with Edax!
        for _ in range(64):
            legal = get_moves_py(P, O)
            if not legal:
                passes += 1
                if passes >= 2:
                    break
                if not get_moves_py(O, P):
                    break
                P, O = O, P
                continue
            passes = 0
            send("go")
            ms = read_edax_move()
            if ms is None:
                break
            if ms == "pass":
                P, O = O, P
                continue
            sq = str_to_sq(ms)
            if not ((legal >> sq) & 1):
                break
            fl = flip_py(sq, P, O)
            P, O = O ^ fl, P | fl | (1 << sq)
            moves.append(ms)

        if len(moves) >= 40:
            games.append("".join(moves))

    try:
        send("quit")
        proc.wait(timeout=2)
    except Exception:
        proc.kill()
    return games

if __name__ == "__main__":
    total_games = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    level = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out_path = sys.argv[3] if len(sys.argv) > 3 else "data/games.txt"
    n_workers = 4
    per_w = total_games // n_workers

    t0 = time.time()
    print(f"Generating {per_w * n_workers} diverse games (level={level}, workers={n_workers})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(play_diverse_worker, [
            (i, per_w, level, 1000 + i * 7919) for i in range(n_workers)
        ]))
    all_games = [g for sub in res for g in sub]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for g in all_games:
            f.write(g + "\n")
    dt = time.time() - t0
    print(f"Wrote {len(all_games)} games to {out_path} in {dt:.1f}s ({len(all_games)/dt:.1f} games/s)")
