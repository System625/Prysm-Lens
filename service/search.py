"""Lens retrieval: clip -> frames -> PE embeddings -> nearest IGDB screenshots -> ranked games."""
import glob, json, os, subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageOps

FRAMES = 16

def cpus() -> int:
    """CPUs this container may use. os.cpu_count() reports the host's cores, and torch starting that many threads
    on a 2-vCPU allowance made the encoder ~4x slower than 2 threads on a laptop (1 Nov)."""
    try:
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, round(int(q) / int(period)))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1

def extract_frames(clip: str, folder: str, n: int = FRAMES) -> list[str]:
    """n frames spread evenly over the clip, skipping the first and last 5% (intros, end cards)."""
    have = sorted(glob.glob(f"{folder}/*.jpg"))
    if have:
        return have
    os.makedirs(folder, exist_ok=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", clip],
                               capture_output=True, text=True).stdout.strip() or 0)
    def grab(i: int) -> None:
        t = dur * (0.05 + 0.9 * i / max(n - 1, 1))
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{t:.2f}", "-i", clip, "-frames:v", "1",
                        "-vf", "scale=-2:720", "-q:v", "3", f"{folder}/{i:02d}.jpg", "-y"], check=False)
    # 16 seeks one after another took 12-20 s on a 2-vCPU host. With the cores for it, all 16 at once take half as long
    # as 4 at a time and write the same bytes (30 Dec, 4 clips).
    with ThreadPoolExecutor(n if cpus() >= 8 else 4) as ex:
        list(ex.map(grab, range(n)))
    return sorted(glob.glob(f"{folder}/*.jpg"))

FLAT_LIMIT = 0.85

def flatness(path: str) -> float:
    """Share of a frame within 12 grey levels of its median: ~0.9 for a TikTok outro, a black fade or a title card,
    well under 0.85 for gameplay."""
    g = np.asarray(ImageOps.grayscale(Image.open(path)).resize((64, 64)), dtype=np.float32)
    return float((np.abs(g - np.median(g)) < 12).mean())

def keep_frames(frames: list[str], limit: float = FLAT_LIMIT) -> list[int]:
    """Indices of the frames worth searching: flat ones (outros, fades, cards) out, unless every frame is flat.
    A phone video of a PC build ended on TikTok's outro and those frames pulled in junk candidates (1 Nov);
    on the 104-clip benchmark dropping them loses nothing and lifts R.E.P.O. from #10 to #2."""
    keep = [i for i, f in enumerate(frames) if flatness(f) <= limit]
    return keep or list(range(len(frames)))

def trim_bars(img: Image.Image, thresh: int = 16) -> Image.Image:
    """Crop near-black letterbox/pillarbox bars."""
    g = np.asarray(ImageOps.grayscale(img), dtype=np.float32)
    rows, cols = np.where(g.mean(1) > thresh)[0], np.where(g.mean(0) > thresh)[0]
    if len(rows) < 10 or len(cols) < 10:
        return img
    return img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))

def views(img: Image.Image) -> list[Image.Image]:
    """The bar-trimmed frame, plus, when it is portrait, its centre, top and bottom 16:9 bands (in that order).
    Vertical video puts gameplay in the middle, or a streamer's webcam over the game: search_rows picks which to use."""
    img = trim_bars(img.convert("RGB"))
    out = [img]
    w, h = img.size
    if h > w:
        bh = int(w * 9 / 16)
        top = (h - bh) // 2
        out += [img.crop((0, top, w, top + bh)), img.crop((0, 0, w, bh)), img.crop((0, h - bh, w, h))]
    return out

# Perception Encoder text embeddings of two webcam prompts and two gameplay prompts (texts inside the file).
_prompts = json.load(open(os.path.join(os.path.dirname(__file__), "webcam-prompts.json")))
WEBCAM, GAME = (np.array(_prompts[k], dtype=np.float32) for k in ("webcam", "game"))
WEBCAM_LIMIT = 0.04

def webcam_score(q: np.ndarray) -> np.ndarray:
    """Per view: how much more it looks like a streamer's webcam than a game. Face bands ~+0.08, gameplay below 0."""
    q = q.astype(np.float32)
    return (q @ WEBCAM.T).max(1) - (q @ GAME.T).max(1)

def search_rows(query: np.ndarray, counts: list[int]) -> np.ndarray:
    """The views to search, from views()' embeddings (counts = views per frame). Landscape frames: the frame.
    Portrait frames: the frame and its centre band, as before, unless it is split into a webcam over (or under)
    the game; then only the bands that aren't webcam. A TikTok with the streamer's face over Fears to Fathom (4 Nov
    phone test) filled the top 10 with live-action FMV games, whose screenshots are people in rooms: the truth was #10,
    #3 searching the game band alone. Splitting only when a frame is clearly split, not adding the bands to every
    portrait frame, is what the 104-clip benchmark allows: R@10 76 -> 77, R@1 and every other clip unchanged
    (bands everywhere: R@1 47 -> 45)."""
    s, rows, i = webcam_score(query), [], 0
    for n in counts:
        if n == 4:
            full, mid, top, bot = range(i, i + 4)
            if max(s[top], s[bot]) > WEBCAM_LIMIT >= min(s[top], s[bot]):
                rows += [r for r in (top, bot, mid) if s[r] <= WEBCAM_LIMIT]
            else:
                rows += [full, mid]
        else:
            rows += list(range(i, i + n))
        i += n
    return query[rows]

HUB_WEIGHT = 0.5  # similarity minus this times the screenshot's hub score
PRIOR_WEIGHT = 0.4  # vote share times 1 + this * log(1 + IGDB total_rating_count)

class Index:
    def __init__(self, base: str, games_path: str | None = None, families_path: str | None = None):
        """<base>-hub.npy (from indexer/hub_scores.py), games_path's rating counts and families_path
        (from indexer/list_families.py) are each optional; without them ranking is the plain vote per game."""
        self.vecs = np.load(f"{base}.npy")
        if self.vecs.dtype == np.int8:  # indexer/quantize.py: int8 per row + a per-row scale; half the bytes of fp16
            self.vecs = self.vecs.astype(np.float32)
            self.vecs *= np.load(f"{base}-scale.npy")[:, None]  # in place: one 2.4 GB array, not two
        else:
            self.vecs = self.vecs.astype(np.float32)
        self.rows = json.load(open(f"{base}.json"))
        self.games = np.array([r["game"] for r in self.rows])
        self.hub = np.load(f"{base}-hub.npy") if os.path.exists(f"{base}-hub.npy") else None
        self.prior = {g["igdb_id"]: float(np.log1p(g.get("total_rating_count") or 0))
                      for g in json.load(open(games_path))} if games_path else {}
        self.family = {int(g): r for g, r in json.load(open(families_path)).items()} if families_path else {}
        self.family_members = defaultdict(list)
        for g, r in self.family.items():
            self.family_members[r].append(g)

    def members(self, game: int) -> list[int]:
        """Every game in this game's family (just the game itself when it has no editions)."""
        return self.family_members.get(self.family.get(game, game), [game])

    def rank(self, query: np.ndarray, k_neighbours: int = 300, top: int = 10, temperature: float = 0.02):
        """query: (V, D) normalised view embeddings. Per view, each game's similarity is its best screenshot
        among the k nearest; the view then casts one vote, split across games by a softmax over those
        similarities. A game's clip score is its share of the votes (0..1). Returns [(game, score)].
        Voting beat summing raw similarities on the pilot (R@10 75 vs 69 of 89): no single frame can
        outweigh the rest just because a game has many near-duplicate screenshots.
        On the full 92k-game catalog two corrections lifted R@10 from 67 to 78 of 109 without losing a hard
        clip: a hub penalty (generic screenshots that sit close to everything stop winning votes) and a mild
        popularity prior on the final score.
        With families loaded, a game's editions vote as one (Days Gone + Days Gone Remastered take one slot,
        not two); the returned game is the member whose screenshots matched best, see members() for the rest."""
        score, by_member = defaultdict(float), defaultdict(float)
        neighbours = self.neighbours(query, k_neighbours)
        for idx, vals in neighbours:
            best, owner = {}, {}
            for i, si in zip(idx, vals):
                g = int(self.games[i])
                f = self.family.get(g, g)
                if si > best.get(f, -9):
                    best[f], owner[f] = float(si), g
            fs = list(best)
            v = np.array([best[f] for f in fs])
            w = np.exp((v - v.max()) / temperature)
            for f, wf in zip(fs, w / w.sum()):
                score[f] += float(wf) / len(neighbours)
                by_member[owner[f]] += float(wf)
        for f in score:
            score[f] *= 1 + PRIOR_WEIGHT * max(self.prior.get(g, 0.0) for g in self.members(f))
        ranked = sorted(score.items(), key=lambda kv: -kv[1])[:top]
        return [(max(self.members(f), key=lambda g: by_member.get(g, 0.0)), s) for f, s in ranked]

    def neighbours(self, query: np.ndarray, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per view, the k nearest screenshots (row ids, hub-penalised similarities). The GPU Space replaces this
        with a torch version that runs inside its GPU slot; rank() votes the same way on either."""
        sims = query.astype(np.float32) @ self.vecs.T
        if self.hub is not None:
            sims -= HUB_WEIGHT * self.hub
        out = []
        for s in sims:
            idx = np.argpartition(-s, k)[:k]
            out.append((idx, s[idx]))
        return out

    def evidence(self, query: np.ndarray, game: int, n: int = 3) -> list[str]:
        """The game's n screenshots closest to any view of the clip: what the verifier is shown for that candidate."""
        rows = np.flatnonzero(self.games == game)
        best = (query.astype(np.float32) @ self.vecs[rows].T).max(0)
        return [self.rows[rows[i]]["image_id"] for i in np.argsort(-best)[:n]]
