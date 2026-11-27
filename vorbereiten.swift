// Mini-Sprachmodell von Digitale Profis: Trainingstext aus deinen eigenen Texten bauen.
//
//   swiftc -O vorbereiten.swift -o programm/vorbereiten
//   programm/vorbereiten <ordner mit texten> <korpus.txt>
//
// Liest alle .txt- und .md-Dateien im Ordner (auch in Unterordnern), vereinheitlicht Umlaute (Unicode NFC),
// fasst Zeilenumbrüche und mehrfache Leerzeichen zusammen und streicht Zeichen, die seltener als 20-mal vorkommen.
// So lernt das Modell nur Zeichen, von denen es genug Beispiele sieht. Eine Datei wird zu einer Zeile.
//
// Lizenz: MIT (siehe LICENSE)
import Foundation

let argumente = CommandLine.arguments
guard argumente.count >= 3 else { print("Aufruf: vorbereiten <ordner mit texten> <korpus.txt>"); exit(1) }
let ordner = URL(fileURLWithPath: argumente[1])
let mindestens = 20

var dateien: [URL] = []
if let liste = FileManager.default.enumerator(at: ordner, includingPropertiesForKeys: nil) {
  for case let url as URL in liste where ["txt", "md"].contains(url.pathExtension.lowercased()) && url.lastPathComponent != "LIESMICH.md" { dateien.append(url) }
}
dateien.sort { $0.path < $1.path }
guard !dateien.isEmpty else {
  print("Im Ordner \(argumente[1]) liegen keine .txt- oder .md-Dateien. Lege dort deine Texte ab und starte noch einmal.")
  exit(1)
}

var teile: [String] = []
var nichtLesbar: [String] = []
for url in dateien {
  guard let roh = (try? String(contentsOf: url, encoding: .utf8)) ?? (try? String(contentsOf: url, encoding: .isoLatin1)) else {
    nichtLesbar.append(url.lastPathComponent); continue
  }
  let text = roh.precomposedStringWithCanonicalMapping
    .components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
  if !text.isEmpty { teile.append(text) }
}
var korpus = teile.joined(separator: "\n")

// seltene Zeichen streichen
var zahl: [Unicode.Scalar: Int] = [:]
for z in korpus.unicodeScalars { zahl[z, default: 0] += 1 }
let selten = Set(zahl.filter { $0.value < mindestens }.keys)
if !selten.isEmpty {
  var s = String.UnicodeScalarView()
  for z in korpus.unicodeScalars where !selten.contains(z) { s.append(z) }
  korpus = String(s)
  while korpus.contains("  ") { korpus = korpus.replacingOccurrences(of: "  ", with: " ") }
}

do {
  try korpus.write(to: URL(fileURLWithPath: argumente[2]), atomically: true, encoding: .utf8)
} catch {
  print("Konnte \(argumente[2]) nicht schreiben: \(error.localizedDescription)"); exit(1)
}

let zeichen = korpus.unicodeScalars.count
let woerter = korpus.split(whereSeparator: { $0 == " " || $0 == "\n" }).count
let verschieden = Set(korpus.unicodeScalars).count
func zahlText(_ n: Int) -> String { let f = NumberFormatter(); f.numberStyle = .decimal; f.locale = Locale(identifier: "de_DE"); return f.string(from: NSNumber(value: n)) ?? "\(n)" }
print("Trainingstext: \(dateien.count - nichtLesbar.count) Dateien, \(zahlText(woerter)) Wörter, \(zahlText(zeichen)) Zeichen, \(verschieden) verschiedene Zeichen → \(argumente[2])")
if !selten.isEmpty { print("Gestrichen, weil seltener als \(mindestens)-mal: \(selten.count) Zeichen") }
if !nichtLesbar.isEmpty { print("Nicht lesbar und übersprungen: \(nichtLesbar.joined(separator: ", "))") }
if zeichen < 5_000 {
  print("Das ist zu wenig Text zum Trainieren. Lege mehr Texte in den Ordner, sinnvoll sind ab 300.000 Zeichen.")
  exit(1)
} else if zeichen < 300_000 {
  print("Hinweis: Das ist recht wenig Text. Das Modell wird ihn schnell auswendig lernen. Mehr Text gibt bessere Ergebnisse.")
}
