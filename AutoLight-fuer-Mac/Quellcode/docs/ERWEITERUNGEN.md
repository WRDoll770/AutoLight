# Erweiterungen zu AutoLight 0.1.0

Diese Seite beschreibt alles, was gegenüber 0.1.0 dazugekommen ist: wie man es bedient, wie es
gespeichert wird und wo es im Code steht. Kurzfassung: [CHANGELOG.md](../CHANGELOG.md).

Die Grundregel: Alles Neue ist aus oder leer, bis man es einschaltet. Eine alte `show.json`
lädt unverändert. Alle neuen Felder haben `#[serde(default)]`, und der Test
`midi::tests::old_show_gets_the_defaults` prüft das.

## MIDI-Controller (Tab „MIDI“)

**Bedienung**
- Gerät wählen: „Automatisch“ nimmt das erste MIDI-Gerät. Geräte, die später angesteckt
  werden, findet AutoLight von selbst (Suche alle 2 s).
- **Lernen:** Rechts eine Aktion anklicken. Oben erscheint „Lernen: …“. Dann am Gerät die Taste
  drücken. Für *Master* und *Intensität* stattdessen einen Fader oder Drehregler bewegen. Esc
  oder „Abbrechen“ beendet das Lernen.
- Jede Taste und jeder Regler, die einmal benutzt wurden, erscheinen in der Mitte als Feld.
  Ohne Gerät legt man Felder unter „Von Hand anlegen“ an.
- Felder belegen:
  - Aktionen lassen sich auf Felder ziehen, Felder untereinander tauschen.
  - Ein Feld zurück in die Liste ziehen (oder Rechtsklick → Leeren) macht es frei.
  - Rechtsklick → „Auslösen (testen)“ probiert eine Taste ohne Gerät aus.
- Arten von Aktionen:
  - „halten“-Aktionen (Flash, Strobe, Zufalls-Strobe, Blackout) wirken, solange die Taste
    gedrückt ist.
  - Schalter wechseln bei jedem Druck. Der grüne Punkt zeigt, ob ein Schalter an ist.
- Tasten, die einen Controller (CC) statt einer Note senden, gehen auch: ab Wert 64 gilt die
  Taste als gedrückt.
- Kanäle werden nicht unterschieden: Note 36 auf Kanal 1 und Kanal 2 ist dieselbe Taste.

**Aktionen** (`midi::actions`)

| Gruppe | Aktionen |
|---|---|
| Halten | Flash, Strobe, Zufalls-Strobe, Blackout |
| Schalter | Automatik, Blackout, KI-Modell, Tempo festhalten |
| Takt | Tap Tempo, „Hier ist die 1“ |
| Intensität | Intensität 0/25/50/75/100 %, ±10 %; Master 50/100 %, ±10 % |
| KI beibringen | „Das ist: Drop“ usw. (nur sichtbar, wenn die Trainings-Bedienung an ist) |
| Szenen | Alle automatisch; je Funktion „nächste Szene“ / „automatisch“ |
| Kamera | nächste / vorige Ansicht, jede gespeicherte Ansicht |
| Szene festhalten | jede Szene der Show (nochmal drücken = freigeben) |
| Regler | Master, Intensität (Fader/Drehregler) |

**Speicherung:** `Show::midi` (`MidiConfig`):
- `enabled` und `port`;
- `notes`: Note → Aktion;
- `cc`: CC → Fader oder Aktion.

**Code**
- `midi.rs`:
  - Aktionen: `actions`, `run`, `is_on`.
  - Eingang: `parse`, `handle`, Lernen in `learn`.
  - Thread mit midir: `spawn`.
- `midi_ui.rs`: die Seite und `assign` (Regeln für Drag & Drop).
- Was eine Taste gerade hält, steht in `Control::pad_*`, getrennt von den Knöpfen auf dem
  Bildschirm, die jedes Bild neu gelesen werden.

## OSC-Ausgabe (Tab „Netzwerk“)

AutoLight schickt einem Pult oder einem anderen Programm, was die Musik gerade tut. Das Pult
behält seine eigene DMX-Ausgabe; über OSC gehen nur Befehle und Werte.

**grandMA3 (Art „grandMA3 (Befehle)“, Präfix `gma3`, Port 8000)**

Die Felder sind Kommandozeilen. Sie gehen als `/gma3/cmd ,s "<Befehl>"` hinaus. Leere Felder
senden nichts.

| Feld | wann | Beispiel |
|---|---|---|
| Tempo ändert sich | bei jeder Änderung um ≥ 1 BPM | `Master 3.1 At BPM {bpm}` (Standard) |
| Jeder Takt | auf jede Eins | `Go+ Sequence 2` |
| Jeder Schlag | auf jeden Beat | `Go+ Sequence 1` |
| Songteil-Wechsel | beim Eintritt in Drop, Build-Up, Breakdown … | `Go Sequence 10` |
| Fader = Musik-Stärke | laufend, 0–100 | `Page1/Fader201` → `/gma3/Page1/Fader201 ,i 73` |

- Platzhalter in den Befehlen: `{bpm}`, `{bar}`, `{beat}` (1–4) und `{section}` (z. B. `drop`).
- Einrichtung in grandMA3:
  1. Menu › In & Out › OSC.
  2. Eine Zeile anlegen: IP des AutoLight-Rechners, Port wie in AutoLight, Präfix `gma3`.
  3. „Receive“ und „Receive Command“ einschalten.
  4. OSC aktivieren.

  Läuft AutoLight auf demselben Rechner wie grandMA3 onPC, ist der Rechner `127.0.0.1`.
- Die Syntax stammt aus dem grandMA3-Handbuch: Remote Inputs › OSC und Keyword „BPM“.
- grandMA2 kann kein OSC. Dort gehen Art-Net/sACN oder MIDI.

**Allgemein (Art „Allgemein (Werte)“, Präfix `autolight`)**

| Adresse | Typ | wann |
|---|---|---|
| `/autolight/bpm` | float | bei Änderung, sonst alle 2 s |
| `/autolight/beat` | int 1–4 | auf jeden Beat |
| `/autolight/bar` | int | auf jede Eins (laufende Taktnummer) |
| `/autolight/section` | string | bei Wechsel, sonst alle 2 s (`intro`, `aufbau`, `drop` …) |
| `/autolight/level` | float 0–1 | bei Änderung, sonst alle 2 s |

**Code:** `osc.rs`
- `Tracker::step` entscheidet aus einem `Snap` (Takt-Uhr, Tempo, Songteil, Stärke), was
  hinausgeht. Diese Funktion ist rein und getestet.
- Der Thread schaut 200-mal pro Sekunde nach, damit Beats pünktlich kommen.
- Konfiguration: `Show::net.osc` (`OscConfig`).

## USB-DMX direkt (Tab „Netzwerk“)

Ein Universum geht ohne Art-Net-Node direkt über ein USB-Interface hinaus.

| Gerät | Protokoll |
|---|---|
| Eurolite USB-DMX512 PRO | Enttec-Pro-Nachrichten, 250 000 Baud |
| Enttec DMX USB Pro | dasselbe, 57 600 Baud |
| FTDI-Adapter (Open DMX, generisch) | rohes DMX: Break ≥ 88 µs, Mark-after-Break, Startcode 0 + 512 Kanäle, 250 000 Baud 8N2 |

- „Anschluss: Automatisch“ nimmt den ersten USB-Seriell-Port:
  - macOS: `/dev/cu.usbserial-…` oder `cu.usbmodem…`;
  - Linux: `/dev/ttyUSB…` oder `ttyACM…`.
- Feste Taktung (Bilder/s aus den DMX-Einstellungen, höchstens 40 bzw. 44). So ruckeln Moving
  Heads nicht.
- Beim Beenden und beim Ausschalten geht ein schwarzes Bild hinaus.
- Ein Open-DMX-Bild braucht auf der Leitung 22,6 ms. Der nächste Break wartet, bis es draußen
  ist.
- Nur ein Programm kann das Interface öffnen. Andere Licht-Software muss dafür zu sein.
- Code: `usbdmx.rs`. Konfiguration: `Show::net.usb` (`UsbConfig`, `UsbDriver`).

## Kamera-Ansichten (Live)

- Bedienung über die Zeile „Kamera“ über der 3D-Ansicht:
  - „+ Ansicht speichern“ merkt sich Blickwinkel, Abstand, Ziel und Modus (3D/Draufsicht/
    Vorderansicht).
  - Ein Klick fliegt in 0,7 s dorthin. Ziehen oder Zoomen bricht den Flug ab.
  - Die Tasten 1–9 wählen die Ansichten, solange kein Textfeld aktiv ist.
  - Rechtsklick: umbenennen, mit der aktuellen Ansicht überschreiben, verschieben, löschen.
- Über MIDI: „nächste/vorige Ansicht“ oder eine bestimmte Ansicht.
- Speicherung: `Show::camera_views` (`CameraView`).
- Code:
  - `view3d::Camera::{save_as, go_to, shows}`; der Flug in `Flight` (weiches Ein- und
    Ausblenden, Abstand logarithmisch, kürzester Drehweg).
  - In `app.rs`: `camera_row`, `camera_requests` (MIDI läuft über `Core.camera_request`).

## Tempo verdoppeln (Tab „Audio“)

- „Verdoppeln unter [100] BPM“ ist standardmäßig aus.
- Ist es an, wird ein erkanntes oder getapptes Tempo unter der Grenze verdoppelt, bis es
  darüber liegt. Das gilt live und beim Tap, nicht in der Song-Analyse des KI-Trainings.
- Bei EDM, Techno und House ist ein Tempo um 64–90 fast immer ein Messfehler (nur jeder zweite
  Beat erkannt).
- Speicherung: `AudioConfig::min_bpm` (0 = aus). Code: `Analyzer::double_slow`.

## 3D: Wände und LED-Bars (Tab „Bühne“)

- „Wände:“ legt fest, wo die Strahlen enden:
  - Seiten, Rückwand („hinter der Bühne/DJ“), Vorderwand („gegenüber“), Decke;
  - der Boden immer.
  - Standard: nur der Boden.
- Speicherung: `Show::walls`.
- Lampen, die mindestens 4-mal so lang wie breit sind (LED-Bars), strahlen über ihre ganze
  Länge als Lichtstreifen.

## KI-Trainings-Bedienung ein-/ausblenden (Tab „KI / MCP“)

- Der Knopf „KI-Training eingeblendet/ausgeblendet“ zeigt oder versteckt alles, womit man dem
  Modell etwas beibringt:
  - den Tab „KI-Training“,
  - die „Das ist gerade …“-Knöpfe,
  - die MIDI-Aktionen „KI beibringen“.
- Das Gelernte bleibt aktiv.
- Standard: eingeblendet, wie in 0.1.0.
- Speicherung: `Show::ai_training_ui`.

## Screenshot-Modus

Neue Umgebungsvariablen, nur zusammen mit `--screenshot`:

| Variable | Wirkung |
|---|---|
| `AL_PREVIEW_DMX="Spot1=200,56,64"` | hält Roh-DMX ab dem ersten Kanal der Lampe (erstes Wort des Namens) |
| `AL_PREVIEW_SOLO="Spot1,Wash2"` | nur diese Lampen leuchten |
| `AL_PREVIEW_CAMVIEWS="Bühne,Publikum"` | legt gespeicherte Kamera-Ansichten an |
| `AL_PREVIEW_MIDI="36=flash,c7=master"` | MIDI-Belegung: Note 36 → Flash, CC 7 → Master |

## Neue Abhängigkeiten

- `midir`: MIDI-Eingang über CoreMIDI, WinMM oder ALSA.
- `serialport`: ohne Standard-Features, also ohne libudev unter Linux.
