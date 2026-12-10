# AutoLight 0.1.0

10. Dezember 2026

AutoLight hört die Musik und steuert dazu passend deine Lampen: automatisch, im Takt, über Art-Net oder sACN.

## Welche Datei brauche ich?

| System | ARM | Intel / AMD |
|---|---|---|
| macOS ab 11 | `AutoLight-0.1.0-mac-arm64.zip` (Apple Silicon, M1 und neuer) | `AutoLight-0.1.0-mac-amd64.zip` |
| Windows 10 / 11 | `AutoLight-0.1.0-windows-arm64.zip` | `AutoLight-0.1.0-windows-amd64.zip` |
| Linux (ab glibc 2.30) | `AutoLight-0.1.0-linux-arm64.tar.gz` | `AutoLight-0.1.0-linux-amd64.tar.gz` |

## Neu

- **Die KI ist schon trainiert.** AutoLight erkennt Songabschnitte wie Intro, Build-Up, Drop und Breakdown sofort, ohne eigenes Training. Die Abschnitte hat sie aus 40 Songs gelernt, Takt und Phrasen aus 188.
- **Eigenes Training baut darauf auf.** Neue Songs ergänzen das Gelernte. Tempo und Takt lernt AutoLight erst ab 10 eigenen Songs mit bestätigtem Raster neu, dann nur noch aus diesen.
- **AutoLight hat ein Icon**, im Dock, in der Taskleiste und im Startmenü.

## Behoben

- „Für anderen Computer einpacken“ nimmt jetzt auch die KI mit, die die „1“ im Takt erkennt. Bisher fehlte sie in der ZIP-Datei.

## Installieren

**macOS:** ZIP entpacken und AutoLight in den Ordner „Programme“ ziehen. Die App ist nicht von Apple beglaubigt, deshalb blockiert macOS den ersten Start. Danach unter Systemeinstellungen → Datenschutz & Sicherheit auf „Dennoch öffnen“ klicken. Den Zugriff auf Mikrofon und lokales Netzwerk erlauben, sonst hört AutoLight nichts oder erreicht die Lampen nicht.

**Windows:** ZIP entpacken und `AutoLight.exe` starten. Die Datei ist nicht signiert. Warnt SmartScreen, auf „Weitere Informationen“ → „Trotzdem ausführen“ klicken. Den Netzwerkzugriff in der Firewall erlauben.

**Linux:** Archiv entpacken und `./installieren.sh` ausführen (ohne root), oder `./autolight` direkt starten. Benötigt ALSA (`libasound2`).

## Aus dem Quellcode bauen

`AutoLight-0.1.0-quellcode.zip` enthält den Quellcode samt Icon und trainierter KI. Mit [Rust](https://rustup.rs) (getestet mit 1.98 und 1.100) im entpackten Ordner:

    cargo build --release

Das Programm liegt danach in `target/release/`. Unter Debian und Ubuntu vorher installieren: `sudo apt install build-essential pkg-config libasound2-dev libfontconfig1-dev libwayland-dev libxkbcommon-dev`.

## Wenn AutoLight dort schon benutzt wurde

Ein vorhandenes Training bleibt erhalten und hat Vorrang vor der mitgelieferten KI. Soll stattdessen das Training eines anderen Computers gelten: dort im Tab „KI-Training“ auf „Für anderen Computer einpacken…“ klicken und die ZIP-Datei hier mit „Von anderem Computer übernehmen…“ laden. Das bisherige Training wird vorher gesichert.

## Download prüfen

Im Ordner mit den Dateien:

- macOS: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`
- Linux: `sha256sum -c SHA256SUMS.txt --ignore-missing`
- Windows (PowerShell): `Get-FileHash AutoLight-0.1.0-windows-amd64.zip` und mit `SHA256SUMS.txt` vergleichen
