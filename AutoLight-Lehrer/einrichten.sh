#!/bin/sh
# Richtet den AutoLight-Lehrer ein (einmalig, ca. 5–10 Minuten): eigene Python-Umgebung in .venv
# mit PyTorch, madmom, Demucs, BeatNet und all-in-one aus den Nachbarordnern.
set -e
cd "$(dirname "$0")"
HIER="$(pwd)"
BEATNET="$HIER/../BeatNet-main"
ALLIN1="$HIER/../all-in-one-main"
[ -d "$BEATNET" ] || { echo "BeatNet-main nicht gefunden (erwartet neben diesem Ordner)"; exit 1; }
[ -d "$ALLIN1" ] || { echo "all-in-one-main nicht gefunden (erwartet neben diesem Ordner)"; exit 1; }

# madmom baut (noch) nicht mit jeder neuen Python-Version: 3.13 ist erprobt
PY="${PYTHON:-python3.13}"
command -v "$PY" >/dev/null || { echo "$PY fehlt – z. B. mit 'brew install python@3.13' installieren"; exit 1; }

"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch torchaudio numpy scipy cython soundfile librosa mido omegaconf hydra-core \
    huggingface_hub demucs matplotlib tqdm
.venv/bin/pip install -q --no-build-isolation "git+https://github.com/CPJKU/madmom"
.venv/bin/pip install -q --no-deps "$BEATNET" "$ALLIN1"

# all-in-one braucht die alten NATTEN-Funktionen, die es für den Mac nicht mehr gibt: Nachbau in
# reinem PyTorch. BeatNet importiert pyaudio nur für das Mikrofon: Platzhalter.
SITE="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
rm -rf "$SITE/natten"
cp -R shims/natten "$SITE/natten"
cp shims/pyaudio.py "$SITE/pyaudio.py"

.venv/bin/python -c "import BeatNet.BeatNet, allin1; print('AutoLight-Lehrer ist eingerichtet.')"
