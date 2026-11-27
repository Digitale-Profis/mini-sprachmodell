#!/usr/bin/env bash
# Mini-Sprachmodell: Trainingstext bauen, Programm übersetzen und trainieren.
#   ./start.sh              trainiert 4.000 Schritte (auf einem aktuellen Mac gut 12 Minuten)
#   ./start.sh 1000         trainiert nur 1.000 Schritte (zum Ausprobieren)
set -euo pipefail
cd "$(dirname "$0")"
SCHRITTE="${1:-4000}"

if ! command -v swiftc >/dev/null 2>&1; then
  echo "Swift fehlt. Auf dem Mac installierst du es mit: xcode-select --install"
  echo "Unter Linux und Windows: https://www.swift.org/install/"
  exit 1
fi

mkdir -p programm ausgabe
echo "1/3 Programme übersetzen …"
swiftc -O -suppress-warnings vorbereiten.swift -o programm/vorbereiten
swiftc -Ounchecked -suppress-warnings minimodell.swift -o programm/minimodell

echo "2/3 Trainingstext aus dem Ordner meine-texte bauen …"
programm/vorbereiten meine-texte ausgabe/korpus.txt

echo "3/3 Training mit $SCHRITTE Schritten …"
programm/minimodell ausgabe/korpus.txt ausgabe/ergebnis.json "$SCHRITTE" satzanfaenge.txt | tee ausgabe/lauf.log
echo
echo "Fertig. Alle Zwischenstände stehen in ausgabe/lauf.log und ausgabe/ergebnis.json."
