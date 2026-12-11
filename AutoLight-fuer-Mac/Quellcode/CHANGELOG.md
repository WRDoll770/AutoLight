# Änderungen

## Unveröffentlicht – Erweiterungen zu 0.1.0

Alles ist neu und abschaltbar. Alte Shows laden weiter: Jedes neue Feld hat einen Standardwert,
mit dem AutoLight sich verhält wie 0.1.0. Ausführlich: [docs/ERWEITERUNGEN.md](docs/ERWEITERUNGEN.md).

### Neu

- **MIDI-Controller** (Tab „MIDI“): beliebige Geräte (Pad-Controller, Keyboard,
  DJ-Controller, Fader-Box …).
  - Belegen durch Lernen: Aktion anklicken, Taste am Gerät drücken. Alternativ per Drag & Drop.
  - Aktionen:
    - Flash/Strobe/Blackout zum Halten,
    - Schalter (Automatik, Blackout, KI-Modell, Tempo festhalten),
    - Tap und „Hier ist die 1“,
    - Intensität/Master in Stufen,
    - Szenen festhalten oder weiterschalten,
    - Kamera-Ansichten,
    - „KI beibringen“.
  - Fader und Drehregler steuern Master und Intensität. Tasten, die CC senden, gehen auch.
- **OSC-Ausgabe** (Tab „Netzwerk“):
  - **grandMA3:** Kommandozeilen über `/gma3/cmd` bei Tempo-Wechsel (Standard
    `Master 3.1 At BPM {bpm}`), auf jeden Takt, auf jeden Schlag und beim Wechsel in einen
    Songteil (Drop, Build-Up …). Ein Executor-Fader kann der Musik-Stärke folgen.
  - **Allgemein:** `/autolight/bpm`, `/beat`, `/bar`, `/section`, `/level` für Resolume,
    TouchDesigner, QLC+, Chataigne usw.
- **USB-DMX direkt** (Tab „Netzwerk“):
  - Eurolite USB-DMX512 PRO und Enttec DMX USB Pro.
  - Generische FTDI-Adapter (Enttec Open DMX USB und Nachbauten): AutoLight erzeugt Break und
    Timing selbst.
  - Ein Universum, feste Taktung bis 40 Bilder/s, schwarz beim Beenden.
- **Kamera-Ansichten** in der Live-Ansicht:
  - speichern, umbenennen, sortieren;
  - wechseln per Klick, mit den Tasten 1–9 oder über MIDI;
  - weicher Kameraflug (0,7 s).
- **Tempo verdoppeln** (Tab „Audio“, Standard aus): Ein erkanntes oder getapptes Tempo unter
  einer Grenze (z. B. 100 BPM) wird verdoppelt. Hilft bei EDM, wenn nur jeder zweite Beat
  erkannt wird.
- **Wände** in der 3D-Ansicht: Strahlen enden am Boden und wahlweise an Seitenwänden,
  Rückwand, Vorderwand und Decke.
- **LED-Bars** (lange, schmale Lampen) leuchten in 3D als Lichtstreifen über ihre ganze Länge.
- **Schalter für die KI-Trainings-Bedienung** (Tab „KI / MCP“): Wer nicht trainiert, blendet
  die Lern-Knöpfe aus. Das Gelernte bleibt aktiv.

### Geändert

- MVR-Export schreibt die echte Programmversion statt fest „0.1.0“.
- Flash, Strobe und Blackout von MIDI-Tasten wirken unabhängig von den Knöpfen auf dem
  Bildschirm.

### Für Entwickler

- Neue Module: `midi.rs`/`midi_ui.rs` (midir), `osc.rs`, `usbdmx.rs` (serialport).
- Der Screenshot-Modus kennt diese Umgebungsvariablen:
  - `AL_PREVIEW_DMX`, `AL_PREVIEW_SOLO`, `AL_PREVIEW_CAMVIEWS`, `AL_PREVIEW_MIDI` (Beispiele
    in `main.rs`).
- „Für anderen Computer einpacken“ packt `CHANGELOG.md` und `docs/` mit ein.
- Tests: 0.1.0 hatte 49 Tests und 1 ignorierten. Jetzt sind es 68 und 2 ignorierte, darunter:
  - MIDI-Lernen,
  - OSC-Bytes und Thread,
  - Open-DMX-Frame,
  - Kameraflug,
  - Tempo-Verdopplung.
