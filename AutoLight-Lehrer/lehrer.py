"""AutoLight-Lehrer: BeatNet and all-in-one teach a running AutoLight over its MCP server.

* all-in-one finds the beats and beats 1 of each training song. Where one constant tempo really
  fits the song and BeatNet (offline, DBN, 4/4) agrees as a cross-check, the grid is confirmed in
  AutoLight (set_grid, source "all-in-one"). all-in-one matched the person's own grids (tempo
  and beat 1); BeatNet alone often wandered or hopped onto the off-beat. AutoLight then learns
  its tempo range, its beat offset and how it recognises beat 1 from those songs.
* all-in-one finds where the song's parts begin. Those times become the song's phrase starts in
  AutoLight (set_phrases, source "all-in-one"); AutoLight learns from them how it recognises
  where an 8-bar phrase starts.

What the person did themselves always wins: a grid the person confirmed is never changed, and a
song the person corrected and trained teaches phrases from the person's own sections.

The two teachers are slow (all-in-one about a minute per song), so several songs are worked on
at once in separate processes (--gleichzeitig, default 3); each song is taught to AutoLight as
soon as its results are there.

Start AutoLight first (with MCP switched on), then:  .venv/bin/python lehrer.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class LehrerFehler(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# AutoLight over MCP (JSON-RPC over HTTP, no session)


class AutoLight:
    def __init__(self, port: int) -> None:
        self.url = f"http://127.0.0.1:{port}/mcp"
        self._id = 0

    def _rpc(self, method: str, params: dict) -> dict:
        self._id += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                msg = json.loads(r.read())
        except urllib.error.URLError as e:
            raise LehrerFehler(
                f"AutoLight antwortet nicht unter {self.url} ({e.reason}). Läuft AutoLight, und ist MCP in den "
                "Einstellungen eingeschaltet?"
            ) from e
        if "error" in msg:
            raise LehrerFehler(msg["error"].get("message", str(msg["error"])))
        return msg["result"]

    def hello(self) -> None:
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "autolight-lehrer", "version": "1"}})
        names = {t["name"] for t in self._rpc("tools/list", {})["tools"]}
        if "set_phrases" not in names:
            raise LehrerFehler("Diese AutoLight-Version kennt set_phrases noch nicht – bitte AutoLight neu bauen "
                               "(cargo build --release) und neu starten.")

    def call(self, name: str, **args) -> dict:
        res = self._rpc("tools/call", {"name": name, "arguments": args})
        text = res["content"][0]["text"] if res.get("content") else ""
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        if res.get("isError"):
            raise LehrerFehler(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
        return value


# ---------------------------------------------------------------------------------------------
# The two teachers, with a cache per music file (so a second run is fast)


def data_dir() -> Path:
    base = os.environ.get("APPDATA") or os.environ.get("HOME") or "."
    return Path(base) / "AutoLight"


CACHE = data_dir() / "Lehrer-Cache"
# all-in-one's scratch folder (demixed stems, spectrograms): one per process, so they don't collide
WORK = CACHE / "_arbeit"


def _write_atomic(f: Path, write) -> None:
    """Write via a temporary file, so another process never reads half a result."""
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as h:
        write(h)
    os.replace(tmp, f)


def cache_key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]


_beatnet = None


def beatnet_beats(path: Path) -> np.ndarray:
    """Beats (s) and their place in the bar (1 = beat 1), BeatNet offline with the DBN."""
    global _beatnet
    f = CACHE / f"{cache_key(path)}.beatnet.npy"
    if f.exists():
        return np.load(f)
    if _beatnet is None:
        from BeatNet.BeatNet import BeatNet

        from madmom.features import DBNDownBeatTrackingProcessor

        _beatnet = BeatNet(1, mode="offline", inference_model="DBN", plot=[], thread=False, device="cpu")
        # the person's music is in 4/4: don't let the tracker settle on 2/4 or 3/4 bars
        _beatnet.estimator = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=50)
    out = np.asarray(_beatnet.process(str(path)), dtype=float)
    _write_atomic(f, lambda h: np.save(h, out))
    return out


def allin1_result(path: Path) -> dict:
    """all-in-one: tempo, beats, beats 1 and the song's parts."""
    f = CACHE / f"{cache_key(path)}.allin1.json"
    if f.exists():
        return json.loads(f.read_text())
    import allin1

    r = allin1.analyze(str(path), device="cpu", demix_dir=WORK / "demix", spec_dir=WORK / "spec",
                       keep_byproducts=False, multiprocess=False)
    out = {"bpm": float(r.bpm), "beats": [float(x) for x in r.beats], "downbeats": [float(x) for x in r.downbeats],
           "segments": [{"start": float(g.start), "end": float(g.end), "label": g.label} for g in r.segments]}
    _write_atomic(f, lambda h: h.write(json.dumps(out).encode()))
    return out


# ---------------------------------------------------------------------------------------------
# Several songs at once: each worker process runs both teachers on one song and fills the cache


def _worker_init(threads: int) -> None:
    global WORK
    # the cores are shared between the workers; their own output would garble the log
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(threads)
    import torch

    torch.set_num_threads(threads)
    WORK = CACHE / f"_arbeit-{os.getpid()}"
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)


GB_PER_WORKER = 5.5  # BeatNet + Demucs + all-in-one in one process, measured with headroom
GB_RESERVE = 12  # for macOS, AutoLight and whatever else is open


def auto_workers() -> int:
    """As many workers as the cores (2 each) and the memory allow."""
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        mem_gb = 16
    return max(1, min((os.cpu_count() or 4) // 2, int((mem_gb - GB_RESERVE) / GB_PER_WORKER)))


def compute(path: str) -> dict:
    """Both teachers on one song (into the cache). What failed, as text: {"beatnet": ..., "allin1": ...}."""
    errors = {}
    for key, fn in (("beatnet", beatnet_beats), ("allin1", allin1_result)):
        try:
            fn(Path(path))
        except Exception as e:  # one file failing must not stop the others
            errors[key] = f"{type(e).__name__}: {e}"
    return errors


# ---------------------------------------------------------------------------------------------
# A constant-tempo grid from tracker beats


@dataclass
class Grid:
    bpm: float
    t0: float  # a beat 1
    on: float  # share of the tracker's beats on the grid (±50 ms)
    start: float
    end: float

    @property
    def beat(self) -> float:
        return 60.0 / self.bpm

    def times(self, every: int = 1) -> np.ndarray:
        step = self.beat * every
        k0, k1 = np.ceil((self.start - self.t0) / step), np.floor((self.end - self.t0) / step)
        return self.t0 + np.arange(k0, k1 + 1) * step


def fit_grid(t: np.ndarray, pos: np.ndarray) -> Grid | None:
    """The constant-tempo grid most of the tracker's beats sit on. Beats are numbered by counting
    along (so a period rounded to the tracker's 10 ms frames can't drift), and stretches where the
    tracker hopped onto the off-beat are left out by keeping the most common phase."""
    if len(t) < 16:
        return None
    p = np.median(np.diff(t))
    k = np.concatenate(([0], np.cumsum(np.maximum(1, np.round(np.diff(t) / p)))))
    b, a = np.polyfit(k, t, 1)
    on = np.ones(len(t), bool)
    for _ in range(3):
        ph = np.mod(t - a, b)
        bins = np.arange(0, b, 0.01)
        dist = np.abs(((ph[None, :] - bins[:, None]) + b / 2) % b - b / 2)
        a = a + bins[np.argmax((dist < 0.03).sum(axis=1))]
        k = np.round((t - a) / b)
        on = np.abs(t - (a + b * k)) < 0.05
        if on.sum() < 16:
            return None
        b, a = np.polyfit(k[on], t[on], 1)
    k = np.round((t - a) / b).astype(int)
    on = np.abs(t - (a + b * k)) < 0.05
    ones = k[(pos == 1) & on] % 4
    if len(ones) == 0:
        return None
    phase = int(np.bincount(ones, minlength=4).argmax())
    return Grid(bpm=60.0 / b, t0=a + b * phase, on=float(on.mean()), start=float(t[0]), end=float(t[-1]))


def share_on(times, grid_times: np.ndarray, start: float, end: float, tol: float = 0.07) -> float:
    ts = np.asarray([x for x in times if start <= x <= end])
    if len(ts) == 0 or len(grid_times) == 0:
        return 0.0
    return float(np.mean(np.min(np.abs(ts[:, None] - grid_times[None, :]), axis=1) <= tol))


def allin1_grid(a1: dict) -> Grid | None:
    """The constant-tempo grid on all-in-one's own beats (its beats 1 mark where the bar starts)."""
    t = np.asarray(a1["beats"], dtype=float)
    ones = np.asarray(a1["downbeats"], dtype=float)
    if len(t) < 16:
        return None
    pos = np.array([1 if len(ones) and np.min(np.abs(ones - x)) < 0.02 else 2 for x in t])
    return fit_grid(t, pos)


def judge_grid(bn: np.ndarray | None, a1: dict | None, min_on: float) -> tuple[Grid | None, str]:
    """The song's grid if it is trustworthy, else None and why not.

    The grid comes from all-in-one: it hears the whole song at once and matched the person's own
    grids (tempo and beat 1), where BeatNet - a causal model built for live use - often wandered
    or hopped onto the off-beat for a while. BeatNet is the cross-check: its tempo (or half or
    double) must match, and most of its beats must sit on the grid's beats or eighths."""
    if a1 is None:
        return None, "all-in-one fehlgeschlagen"
    g = allin1_grid(a1)
    if g is None:
        return None, "all-in-one fand zu wenige Schläge"
    if g.on < min_on:
        return None, f"kein festes Tempo (nur {g.on:.0%} der Schläge passen auf ein Raster – Tempowechsel oder Schnitte im Song)"
    beat = g.beat
    # beat 1: all-in-one's beats 1 vote for one of the four places in the bar
    ones = np.asarray([t for t in a1["downbeats"] if g.start <= t <= g.end])
    k = np.round((ones - g.t0) / beat)
    near = np.abs(ones - (g.t0 + k * beat)) <= 0.07
    if near.sum() < 8:
        return None, "zu wenige Einsen von all-in-one im Raster"
    votes = np.bincount((k[near].astype(int)) % 4, minlength=4)
    phase = int(votes.argmax())
    sure = votes[phase] / votes.sum()
    if sure < 0.7:
        return None, f"die 1 ist nicht eindeutig (all-in-one: nur {sure:.0%} der Einsen auf einer Lage)"
    bar = 4 * beat
    t0 = g.t0 + phase * beat
    t0 -= np.floor(t0 / bar) * bar  # the first beat 1 inside the song
    g = Grid(bpm=g.bpm, t0=float(t0), on=g.on, start=g.start, end=g.end)
    # the cross-check with BeatNet
    if bn is None or len(bn) < 16:
        return None, "keine Gegenprobe (BeatNet fand zu wenige Schläge)"
    ratio = float(np.median(np.diff(bn[:, 0]))) / beat
    if not any(abs(ratio / r - 1) < 0.06 for r in (0.5, 1.0, 2.0)):
        return None, f"Tempo uneinig (all-in-one {g.bpm:.1f}, BeatNet etwa {g.bpm / ratio:.0f} BPM)"
    q = g.times()
    eighths = np.sort(np.concatenate([q, q[:-1] + beat / 2]))
    agree = share_on(bn[:, 0], eighths, g.start, g.end, tol=0.05)
    if agree < 0.8:
        return None, f"BeatNet widerspricht (nur {agree:.0%} seiner Schläge im Raster)"
    return g, f"{g.on:.0%} der Schläge im Raster, die 1 zu {sure:.0%} eindeutig, BeatNet bestätigt {agree:.0%}"


def phrase_starts(a1: dict) -> list[float]:
    return [round(s["start"], 3) for s in a1["segments"] if s["label"] not in ("start", "end") and s["start"] > 0.5]


# ---------------------------------------------------------------------------------------------


def wait_ready(al: "AutoLight", sid: int, limit_s: float = 1800) -> dict:
    """Den Song aus AutoLights Übersicht, sobald er nicht mehr analysiert wird (höchstens limit_s)."""
    end = time.time() + limit_s
    while True:
        s = next((x for x in al.call("training_overview")["songs"] if x["song_id"] == sid), None)
        if s is None:
            return {"status": "nicht mehr in AutoLight"}
        if s["status"] == "bereit" or s["status"].startswith("Fehler") or time.time() > end:
            return s
        time.sleep(5)


def teach(al: AutoLight, s: dict, errors: dict, args) -> tuple[str, str]:
    """Teach one song whose teacher results are in the cache. Returns what happened (grid, phrases)."""
    sid, path = s["song_id"], Path(s["datei"])
    raster, phrasen = "", ""
    a1 = None if "allin1" in errors else allin1_result(path)
    if args.nur != "phrasen":
        if s.get("raster_bestaetigt") and s.get("raster_bestaetigt_von") == "Person":
            raster = "dein Raster bleibt"
        elif "beatnet" in errors:
            raster = f"nicht gesetzt: BeatNet fehlgeschlagen ({errors['beatnet']})"
        else:
            g, why = judge_grid(beatnet_beats(path), a1, args.min_konstant)
            if g is None:
                raster = f"nicht gesetzt: {why}"
            elif args.trocken:
                raster = f"würde setzen: {g.bpm:.2f} BPM, 1 bei {g.t0:.3f} s ({why})"
            else:
                try:
                    r = al.call("set_grid", song_id=sid, bpm=round(g.bpm, 4), beat_one_s=round(g.t0, 4),
                                source="all-in-one", keep_person=True, confirm=True)
                    st = r.get("vergleich_mit_analyse") or {}
                    raster = (f"✔ {g.bpm:.2f} BPM ({why}); AutoLight hörte {st.get('bpm_detected', 0):.1f} BPM, "
                              f"Versatz {st.get('offset_ms', 0):+.0f} ms, 1 richtig {100 * st.get('one_right', 0):.0f} %")
                except LehrerFehler as e:
                    raster = f"nicht gesetzt: {e}"
    if args.nur != "raster":
        if a1 is None:
            phrasen = f"nicht gesetzt: all-in-one fehlgeschlagen ({errors['allin1']})"
        else:
            starts = phrase_starts(a1)
            if args.trocken:
                phrasen = f"würde {len(starts)} Phrasenstarts setzen"
            else:
                try:
                    r = al.call("set_phrases", song_id=sid, starts_s=starts, source="all-in-one")
                    phrasen = f"✔ {len(starts)} Phrasenstarts" + (f" – {r['hinweis']}" if r.get("hinweis") else "")
                    if r.get("analyse"):
                        phrasen += " (wird neu analysiert)"
                except LehrerFehler as e:
                    phrasen = f"nicht gesetzt: {e}"
    return raster, phrasen


def main() -> int:
    ap = argparse.ArgumentParser(description="BeatNet und all-in-one trainieren AutoLight (Raster und Phrasen).")
    ap.add_argument("--port", type=int, default=3917, help="MCP-Port von AutoLight (Standard 3917)")
    ap.add_argument("--songs", help="nur diese song_ids, z. B. 3,7,12")
    ap.add_argument("--nur", choices=["raster", "phrasen"], help="nur das Raster (BeatNet) oder nur die Phrasen (all-in-one)")
    ap.add_argument("--trocken", action="store_true", help="nur zeigen, was passieren würde – nichts in AutoLight ändern")
    ap.add_argument("--min-konstant", type=float, default=0.85,
                    help="Anteil der Schläge, die auf ein festes Tempo passen müssen (Standard 0.85)")
    ap.add_argument("--warten", action="store_true",
                    help="Songs, die AutoLight noch analysiert, nicht überspringen: währenddessen rechnen und dann einlernen")
    ap.add_argument("--gleichzeitig", type=int, default=0,
                    help="so viele Songs gleichzeitig rechnen (Standard: so viele, wie Kerne und Arbeitsspeicher hergeben)")
    ap.add_argument("--neu", action="store_true", help="auch Songs, die der Lehrer schon eingelernt hat, noch einmal")
    args = ap.parse_args()

    al = AutoLight(args.port)
    try:
        al.hello()
        overview = al.call("training_overview")
    except LehrerFehler as e:
        print(f"Fehler: {e}")
        return 1
    CACHE.mkdir(parents=True, exist_ok=True)
    only = {int(x) for x in args.songs.split(",")} if args.songs else None
    songs = [s for s in overview["songs"] if only is None or s["song_id"] in only]
    print(f"{len(songs)} Songs in AutoLights KI-Training{' (Probelauf, es wird nichts geändert)' if args.trocken else ''}\n")

    rows = []
    todo = []
    for s in songs:
        name = s["name"]
        if s.get("phrasen_von") == "all-in-one" and not args.neu:
            rows.append((name, "schon eingelernt", ""))
        elif not Path(s["datei"]).is_file():
            rows.append((name, "übersprungen: Musikdatei nicht auf diesem Computer", ""))
        elif s["status"] != "bereit" and not (args.warten and not s["status"].startswith("Fehler")):
            rows.append((name, f"übersprungen: {s['status']}", ""))
        else:
            todo.append(s)
    n = args.gleichzeitig if args.gleichzeitig > 0 else auto_workers()
    n = max(1, min(n, len(todo)))
    threads = max(1, (os.cpu_count() or 4) // n)
    print(f"{len(todo)} Songs zu lernen, {n} gleichzeitig ({threads} Kerne je Song)\n", flush=True)

    done = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(threads,)) as pool:
        jobs = {pool.submit(compute, s["datei"]): s for s in todo}
        for fut in as_completed(jobs):
            s = jobs[fut]
            name = s["name"]
            try:
                errors = fut.result()
            except Exception as e:  # the worker process itself died
                errors = {"beatnet": f"{type(e).__name__}: {e}", "allin1": f"{type(e).__name__}: {e}"}
            if s["status"] != "bereit":
                s = wait_ready(al, s["song_id"])
                s.setdefault("name", name)
                if s["status"] != "bereit":
                    rows.append((name, f"übersprungen: {s['status']}", ""))
                    continue
            done += 1
            left = (time.time() - t_start) / done * (len(todo) - done) / 60
            print(f"▶ [{done}/{len(todo)}, noch ca. {left:.0f} min] {name}", flush=True)
            try:
                raster, phrasen = teach(al, s, errors, args)
            except LehrerFehler as e:
                raster, phrasen = f"Fehler: {e}", ""
            rows.append((name, raster, phrasen))
            print(f"   Raster:  {raster}\n   Phrasen: {phrasen}", flush=True)
    for d in CACHE.glob("_arbeit*"):
        shutil.rmtree(d, ignore_errors=True)

    print("\n=== Ergebnis ===")
    for name, raster, phrasen in rows:
        print(f"{name[:50]:50}  Raster: {raster or '-'}")
        if phrasen:
            print(f"{'':50}  Phrasen: {phrasen}")
    if not args.trocken:
        m = al.call("training_overview")["raster_modell"]
        print(f"\nAutoLights Raster-Training jetzt: {m['songs']} Songs, Tempo {m['tempo_bereich_bpm'][0]:.0f}–"
              f"{m['tempo_bereich_bpm'][1]:.0f} BPM, Versatz {m['versatz_ms']:+.0f} ms, die 1 richtig "
              f"{m['eins_richtig_prozent_vorher_nachher'][0]:.0f} % → {m['eins_richtig_prozent_vorher_nachher'][1]:.0f} %")
        print(f"Phrasen: {m['phrasen_songs']} Songs, Phrasenstart richtig {m['phrasenstart_richtig_prozent_vorher_nachher'][0]:.0f} % → "
              f"{m['phrasenstart_richtig_prozent_vorher_nachher'][1]:.0f} %")
        print("Songs, die neu analysiert werden, lernen im Hintergrund weiter – das KI-Training zeigt den Stand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
