# Mini-Sprachmodell zum Selbertrainieren

Ein winziges Sprachmodell, das du auf deinem eigenen Rechner mit deinen eigenen Texten trainierst. Es nutzt denselben Bauplan wie die großen Sprachmodelle, einen Transformer, ist aber sehr viel kleiner. Du kannst zusehen, wie aus zufälligen Zeichen nach und nach Wörter und Sätze werden, die nach deinen Texten klingen.

Das Programm stammt aus unserem Versuch für die Reihe „KI einfach verstehen“ von [Digitale Profis](https://digitaleprofis.de). Wie wir es gebaut haben und was dabei herauskam, steht im Artikel [Wie wir ein eigenes Sprachmodell trainiert haben](https://digitaleprofis.de/eigenes-sprachmodell-trainiert/).

## Was du brauchst

- **Einen Mac.** Ein Modell mit Apple-Chip (M1 oder neuer) ist am schnellsten, ein Intel-Mac geht auch.
- **Die kostenlosen Entwicklerwerkzeuge von Apple.** Öffne das Programm Terminal und gib ein:

  ```
  xcode-select --install
  ```

  Wenn sie schon installiert sind, meldet der Befehl das einfach.
- **Eigene Texte**, am besten mehrere Hundert Seiten in einer Sprache (Details unten).

Linux und Windows gehen auch, wenn dort [Swift installiert](https://www.swift.org/install/) ist. Dann fehlt allerdings Apples Rechenbibliothek Accelerate, und das Programm nutzt eine einfache Ersatzlösung in Swift. Das Ergebnis ist dasselbe, das Training dauert aber mehrere Stunden. Starte dort am besten erst einmal mit 1.000 Schritten.

## So geht’s

1. **Lade dieses Starterkit herunter**, zum Beispiel über den grünen Knopf „Code“ und „Download ZIP“ oben auf dieser Seite, und entpacke es.
2. **Lege deine Texte in den Ordner `meine-texte`.** Erlaubt sind reine Textdateien im Format `.txt` und `.md` (keine Word-Dokumente oder PDFs), gern auch in Unterordnern.
3. **Passe die Satzanfänge an.** In `satzanfaenge.txt` steht, welche Sätze das Modell während des Trainings weiterschreiben soll, eine Zeile je Satzanfang. Nimm Anfänge, die zu deinen Texten passen.
4. **Starte das Training.** Öffne das Terminal, wechsle in den Ordner des Starterkits und starte das Skript:

   ```
   cd ~/Downloads/mini-sprachmodell-main
   ./start.sh
   ```

   Den Pfad passt du an den Ort an, an dem der Ordner bei dir liegt. Du kannst den Ordner auch aus dem Finder ins Terminal ziehen, nachdem du `cd ` getippt hast.

Das Skript übersetzt den Programmcode in ausführbare Programme, baut aus deinen Texten den Trainingstext und trainiert das Modell 4.000 Schritte lang. Auf einem aktuellen Mac dauert das rund 12 bis 20 Minuten. Zum ersten Ausprobieren reichen auch weniger Schritte:

```
./start.sh 1000
```

## Was du siehst

Zu Beginn und in festen Abständen hält das Training kurz an, misst den Fehler und lässt das Modell deine Satzanfänge weiterschreiben, jeweils 160 Zeichen lang:

```
── Schritt 200 · 47 s · Fehler (Kontrolle) 2.110 ──
  Zum Abendessen gibt es heuten mauch eine Fantigegent. Wir has, die die …
```

- **Schritt** zählt die Trainingsrunden. In jeder Runde liest das Modell 32 Ausschnitte von je 96 Zeichen.
- **Fehler (Kontrolle)** misst, wie gut das Modell Text vorhersagt, den es nie gesehen hat. Je kleiner, desto besser. Zu Beginn liegt er bei reinem Raten, also ungefähr beim natürlichen Logarithmus der Zahl verschiedener Zeichen (bei 71 Zeichen etwa 4,26). Unser Modell kam am Ende auf 1,24.
- **Die Textproben** zeigen, was das Modell gelernt hat. Erst Zeichensalat, dann einzelne Wörter, dann Satzteile und am Ende Sätze, die nach deinen Texten klingen, aber keinen Sinn ergeben müssen.

Alle Zwischenstände landen in `ausgabe/lauf.log`, zusammen mit dem Fehlerverlauf auch in `ausgabe/ergebnis.json`.

## Wie viel Text?

- **Unter 5.000 Zeichen** startet das Training nicht.
- **Unter 300.000 Zeichen** (etwa 50.000 Wörter) lernt das Modell den Text schnell auswendig. Du erkennst das daran, dass der Kontrollfehler irgendwann nicht mehr sinkt oder wieder steigt.
- **Rund 500.000 bis 2 Millionen Zeichen** sind ein guter Bereich. Wir haben mit 788.038 Zeichen trainiert, das sind die Mitschriften von 195 Kursvideos mit 115.543 Wörtern.
- **Mehr Text** schadet nicht. Die Dauer hängt nur von der Zahl der Schritte ab. Bei sehr viel Text sieht das Modell in 4.000 Schritten aber nur einen Teil davon.

Das Modell arbeitet mit einzelnen Zeichen. Zeichen, die seltener als 20-mal vorkommen, streicht die Vorbereitung, damit das Modell nur Zeichen lernt, von denen es genug Beispiele sieht. Deine Texte verlassen dabei nie deinen Rechner.

## Was im Starterkit steckt

| Datei | Inhalt |
|---|---|
| `minimodell.swift` | das Sprachmodell: Bauplan, Training, Rückrechnung und Textausgabe in rund 400 Zeilen, ohne KI-Bibliothek |
| `vorbereiten.swift` | baut aus deinen Texten den Trainingstext |
| `start.sh` | übersetzt beide Programme und startet Vorbereitung und Training |
| `pruefen.sh` | prüft die von Hand geschriebene Rückrechnung mit einer Zahlenprobe |
| `satzanfaenge.txt` | die Satzanfänge, die das Modell weiterschreibt |
| `meine-texte/` | hier kommen deine Texte hinein |

## Die Technik in Kürze

- Decoder-Transformer mit LayerNorm vor jedem Block, gelernten Positions-Embeddings und kausaler Maske
- 4 Schichten, Breite 128, 4 Aufmerksamkeitsköpfe, Feed-Forward mit 512 Neuronen und ReLU, bei 71 Zeichen insgesamt 823.879 Parameter
- Kontext 96 Zeichen, 95 Prozent des Textes für das Training, 5 Prozent zur Kontrolle
- Adam (β1 = 0,9, β2 = 0,99), Gradienten-Clipping auf Norm 1, Lernrate mit 100 Schritten Warm-up bis 0,002 und Kosinus-Abfall auf 0,0002
- Batches aus 32 × 96 Zeichen, Float32, Matrixmultiplikation mit Accelerate (`cblas_sgemm`)
- Textproben mit Temperatur 0,7, Zufall mit festen Startwerten: Derselbe Text ergibt bei jedem Lauf dieselben Zwischenstände

Die Rückrechnung (Backpropagation) ist für jeden Baustein von Hand geschrieben. `./pruefen.sh` vergleicht sie an einer Miniversion des Modells mit einer Zahlenprobe und meldet „Ableitungen stimmen“, wenn die Abweichung unter 0,01 Prozent liegt.

## Lizenz

MIT, siehe [LICENSE](LICENSE). Du darfst den Code frei nutzen, verändern und weitergeben, solange der Lizenzhinweis erhalten bleibt.
