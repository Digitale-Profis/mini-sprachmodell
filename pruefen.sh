#!/usr/bin/env bash
# Prüft die Rückrechnung: Eine Miniversion des Modells verstellt einzelne Regler minimal und vergleicht die
# gemessene Änderung des Fehlers mit der berechneten. Braucht zuerst einen Trainingstext (./start.sh einmal starten).
set -euo pipefail
cd "$(dirname "$0")"
[ -f ausgabe/korpus.txt ] || { echo "Erst ./start.sh starten, damit ausgabe/korpus.txt entsteht."; exit 1; }
mkdir -p programm
swiftc -O -suppress-warnings -D DOPPELT minimodell.swift -o programm/pruefung
programm/pruefung ausgabe/korpus.txt - pruefen
