// Mini-Sprachmodell von Digitale Profis · https://digitaleprofis.de/eigenes-sprachmodell-trainiert/
//
// Ein winziges Sprachmodell, von Grund auf geschrieben, ohne KI-Bibliothek. Es ist gebaut wie die großen
// Sprachmodelle (Transformer: Embeddings, Aufmerksamkeit, Schichten), nur sehr klein und mit einzelnen Zeichen
// statt Wortteilen. Es lernt allein dadurch, dass es immer wieder das nächste Zeichen vorhersagt. An festen
// Haltepunkten misst es seinen Fehler und schreibt eigene Satzanfänge weiter.
//
// Am einfachsten startest du alles mit ./start.sh (siehe README.md). Von Hand:
//   swiftc -Ounchecked minimodell.swift -o programm/minimodell
//   programm/minimodell <korpus.txt> <ergebnis.json> [schritte=4000] [satzanfaenge.txt]
// Prüfung der Rückrechnung (doppelte Genauigkeit, Miniversion):
//   swiftc -O -D DOPPELT minimodell.swift -o programm/pruefung && programm/pruefung <korpus.txt> - pruefen
//
// Auf dem Mac rechnet Apples Bibliothek Accelerate die großen Matrixmultiplikationen. Auf anderen Systemen (oder mit
// -D OHNE_ACCELERATE) übernimmt das eine einfache Ersatzrechnung in Swift, die deutlich langsamer ist.
//
// Lizenz: MIT (siehe LICENSE)
import Foundation
#if canImport(Accelerate) && !OHNE_ACCELERATE
import Accelerate
#endif

#if DOPPELT
typealias R = Double
#else
typealias R = Float
#endif

// C (m×n) = op(A) · op(B) [+ C], zeilenweise gespeichert
@inline(__always) func gemm(_ ta: Bool, _ tb: Bool, _ m: Int, _ n: Int, _ k: Int, _ a: UnsafePointer<R>, _ lda: Int, _ b: UnsafePointer<R>, _ ldb: Int, _ c: UnsafeMutablePointer<R>, _ ldc: Int, dazu: Bool = false) {
  #if canImport(Accelerate) && !OHNE_ACCELERATE
  #if DOPPELT
  cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, Int32(m), Int32(n), Int32(k), 1, a, Int32(lda), b, Int32(ldb), dazu ? 1 : 0, c, Int32(ldc))
  #else
  cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, Int32(m), Int32(n), Int32(k), 1, a, Int32(lda), b, Int32(ldb), dazu ? 1 : 0, c, Int32(ldc))
  #endif
  #else
  // Ersatzrechnung ohne Accelerate: dieselbe Mathematik, nur langsamer
  if !dazu { for i in 0..<m { for j in 0..<n { c[i * ldc + j] = 0 } } }
  for i in 0..<m {
    for p in 0..<k {
      let av = ta ? a[p * lda + i] : a[i * lda + p]
      if av == 0 { continue }
      for j in 0..<n { c[i * ldc + j] += av * (tb ? b[j * ldb + p] : b[p * ldb + j]) }
    }
  }
  #endif
}

// Zufall mit festem Startwert (gleiches Ergebnis bei jedem Lauf)
struct Zufall {
  var s: UInt64
  mutating func naechste() -> UInt64 { s &+= 0x9E3779B97F4A7C15; var z = s; z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB; return z ^ (z >> 31) }
  mutating func gleich() -> Double { Double(naechste() >> 11) / Double(1 << 53) }
  mutating func normal() -> Double { let u = max(gleich(), 1e-12), v = gleich(); return (-2 * log(u)).squareRoot() * cos(2 * Double.pi * v) }
  mutating func bis(_ n: Int) -> Int { Int(naechste() % UInt64(n)) }
}

// Ein Satz „Regler“ (Parameter) mit Ableitung und Adam-Zustand
final class P {
  var w: [R], g: [R], m: [R], v: [R]
  let name: String
  init(_ name: String, _ n: Int, streuung: Double, _ z: inout Zufall, wert: R? = nil) {
    self.name = name
    w = (0..<n).map { _ in wert ?? R(z.normal() * streuung) }
    g = [R](repeating: 0, count: n); m = g; v = g
  }
}

struct Groesse { var V: Int, T: Int, d: Int, H: Int, L: Int, B: Int }

final class Modell {
  let G: Groesse
  var tok: P, pos: P, lnfG: P, lnfB: P, wu: P, bu: P
  var ln1G: [P] = [], ln1B: [P] = [], wq: [P] = [], bq: [P] = [], wk: [P] = [], bk: [P] = [], wv: [P] = [], bv: [P] = [], wo: [P] = [], bo: [P] = []
  var ln2G: [P] = [], ln2B: [P] = [], w1: [P] = [], b1: [P] = [], w2: [P] = [], b2: [P] = []
  var alle: [P] = []

  init(_ G: Groesse, _ z: inout Zufall) {
    self.G = G
    let d = G.d, s = 0.02, sRest = 0.02 / (2.0 * Double(G.L)).squareRoot()
    tok = P("tok", G.V * d, streuung: s, &z); pos = P("pos", G.T * d, streuung: s, &z)
    for l in 0..<G.L {
      ln1G.append(P("ln1g\(l)", d, streuung: 0, &z, wert: 1)); ln1B.append(P("ln1b\(l)", d, streuung: 0, &z, wert: 0))
      wq.append(P("wq\(l)", d * d, streuung: s, &z)); bq.append(P("bq\(l)", d, streuung: 0, &z, wert: 0))
      wk.append(P("wk\(l)", d * d, streuung: s, &z)); bk.append(P("bk\(l)", d, streuung: 0, &z, wert: 0))
      wv.append(P("wv\(l)", d * d, streuung: s, &z)); bv.append(P("bv\(l)", d, streuung: 0, &z, wert: 0))
      wo.append(P("wo\(l)", d * d, streuung: sRest, &z)); bo.append(P("bo\(l)", d, streuung: 0, &z, wert: 0))
      ln2G.append(P("ln2g\(l)", d, streuung: 0, &z, wert: 1)); ln2B.append(P("ln2b\(l)", d, streuung: 0, &z, wert: 0))
      w1.append(P("w1\(l)", d * 4 * d, streuung: s, &z)); b1.append(P("b1\(l)", 4 * d, streuung: 0, &z, wert: 0))
      w2.append(P("w2\(l)", 4 * d * d, streuung: sRest, &z)); b2.append(P("b2\(l)", d, streuung: 0, &z, wert: 0))
    }
    lnfG = P("lnfg", d, streuung: 0, &z, wert: 1); lnfB = P("lnfb", d, streuung: 0, &z, wert: 0)
    wu = P("wu", d * G.V, streuung: s, &z); bu = P("bu", G.V, streuung: 0, &z, wert: 0)
    alle = [tok, pos]
    for l in 0..<G.L { alle += [ln1G[l], ln1B[l], wq[l], bq[l], wk[l], bk[l], wv[l], bv[l], wo[l], bo[l], ln2G[l], ln2B[l], w1[l], b1[l], w2[l], b2[l]] }
    alle += [lnfG, lnfB, wu, bu]
  }
  var regler: Int { alle.reduce(0) { $0 + $1.w.count } }

  // ── Bausteine ──
  // y (n×aus) = x (n×ein) · W + b
  func linear(_ x: [R], _ n: Int, _ ein: Int, _ aus: Int, _ W: P, _ b: P) -> [R] {
    var y = [R](repeating: 0, count: n * aus)
    gemm(false, false, n, aus, ein, x, ein, W.w, aus, &y, aus)
    for i in 0..<n { for j in 0..<aus { y[i * aus + j] += b.w[j] } }
    return y
  }
  // Ableitungen für W, b sammeln; gibt die Ableitung nach x zurück
  func linearZurueck(_ x: [R], _ dy: [R], _ n: Int, _ ein: Int, _ aus: Int, _ W: P, _ b: P) -> [R] {
    gemm(true, false, ein, aus, n, x, ein, dy, aus, &W.g, aus, dazu: true)
    for i in 0..<n { for j in 0..<aus { b.g[j] += dy[i * aus + j] } }
    var dx = [R](repeating: 0, count: n * ein)
    gemm(false, true, n, ein, aus, dy, aus, W.w, aus, &dx, ein)
    return dx
  }
  struct Norm { var xhat: [R], inv: [R] }
  func norm(_ x: [R], _ n: Int, _ g: P, _ b: P) -> ([R], Norm) {
    let d = G.d
    var y = [R](repeating: 0, count: n * d), xhat = y, inv = [R](repeating: 0, count: n)
    for i in 0..<n {
      var mu: R = 0; for j in 0..<d { mu += x[i * d + j] }; mu /= R(d)
      var va: R = 0; for j in 0..<d { let a = x[i * d + j] - mu; va += a * a }; va /= R(d)
      let iv = 1 / (va + 1e-5).squareRoot(); inv[i] = iv
      for j in 0..<d { let h = (x[i * d + j] - mu) * iv; xhat[i * d + j] = h; y[i * d + j] = h * g.w[j] + b.w[j] }
    }
    return (y, Norm(xhat: xhat, inv: inv))
  }
  func normZurueck(_ dy: [R], _ c: Norm, _ n: Int, _ g: P, _ b: P) -> [R] {
    let d = G.d
    var dx = [R](repeating: 0, count: n * d)
    for i in 0..<n {
      var m1: R = 0, m2: R = 0
      for j in 0..<d {
        let dyj = dy[i * d + j], h = c.xhat[i * d + j]
        g.g[j] += dyj * h; b.g[j] += dyj
        let dh = dyj * g.w[j]; m1 += dh; m2 += dh * h
      }
      m1 /= R(d); m2 /= R(d)
      for j in 0..<d { dx[i * d + j] = c.inv[i] * (dy[i * d + j] * g.w[j] - m1 - c.xhat[i * d + j] * m2) }
    }
    return dx
  }

  struct Schicht { var xEin: [R] = [], n1 = Norm(xhat: [], inv: []), a: [R] = [], q: [R] = [], k: [R] = [], v: [R] = [], p: [R] = [], o: [R] = [], xMitte: [R] = [], n2 = Norm(xhat: [], inv: []), mEin: [R] = [], h1: [R] = [] }

  // Vorwärts: idx (B·T Zeichen) → Logits (B·T × V). Mit Zielen: Fehler und (auf Wunsch) Ableitungen.
  func lauf(_ idx: [Int], B: Int, T: Int, ziele: [Int]? = nil, lernen: Bool = false) -> (logits: [R], fehler: Double) {
    let d = G.d, H = G.H, dh = d / H, n = B * T, V = G.V
    let skala = 1 / R(dh).squareRoot()
    var x = [R](repeating: 0, count: n * d)
    for i in 0..<n { let t = i % T, c = idx[i]; for j in 0..<d { x[i * d + j] = tok.w[c * d + j] + pos.w[t * d + j] } }
    var cache: [Schicht] = []
    var qb = [R](repeating: 0, count: T * dh), kb = qb, vb = qb, ob = qb, s = [R](repeating: 0, count: T * T)
    for l in 0..<G.L {
      var c = Schicht()
      c.xEin = x
      let (a, n1) = norm(x, n, ln1G[l], ln1B[l]); c.a = a; c.n1 = n1
      c.q = linear(a, n, d, d, wq[l], bq[l]); c.k = linear(a, n, d, d, wk[l], bk[l]); c.v = linear(a, n, d, d, wv[l], bv[l])
      c.o = [R](repeating: 0, count: n * d); c.p = [R](repeating: 0, count: B * H * T * T)
      for b in 0..<B { for h in 0..<H {
        for t in 0..<T { let r = (b * T + t) * d + h * dh; for j in 0..<dh { qb[t * dh + j] = c.q[r + j]; kb[t * dh + j] = c.k[r + j]; vb[t * dh + j] = c.v[r + j] } }
        gemm(false, true, T, T, dh, qb, dh, kb, dh, &s, T)
        // jedes Zeichen darf nur auf sich und frühere Zeichen schauen
        for i in 0..<T {
          var mx = -R.greatestFiniteMagnitude
          for j in 0...i { s[i * T + j] *= skala; if s[i * T + j] > mx { mx = s[i * T + j] } }
          var su: R = 0
          for j in 0...i { let e = exp(s[i * T + j] - mx); s[i * T + j] = e; su += e }
          for j in 0..<T { s[i * T + j] = j <= i ? s[i * T + j] / su : 0 }
        }
        gemm(false, false, T, dh, T, s, T, vb, dh, &ob, dh)
        let pOff = (b * H + h) * T * T
        for i in 0..<(T * T) { c.p[pOff + i] = s[i] }
        for t in 0..<T { let r = (b * T + t) * d + h * dh; for j in 0..<dh { c.o[r + j] = ob[t * dh + j] } }
      } }
      let y = linear(c.o, n, d, d, wo[l], bo[l])
      for i in 0..<(n * d) { x[i] += y[i] }
      c.xMitte = x
      let (mEin, n2) = norm(x, n, ln2G[l], ln2B[l]); c.mEin = mEin; c.n2 = n2
      var h1 = linear(mEin, n, d, 4 * d, w1[l], b1[l])
      for i in 0..<h1.count { if h1[i] < 0 { h1[i] = 0 } }
      c.h1 = h1
      let y2 = linear(h1, n, 4 * d, d, w2[l], b2[l])
      for i in 0..<(n * d) { x[i] += y2[i] }
      cache.append(c)
    }
    let (xf, nf) = norm(x, n, lnfG, lnfB)
    var logits = linear(xf, n, d, V, wu, bu)
    guard let ziele = ziele else { return (logits, 0) }
    // Fehler: wie unwahrscheinlich fand das Modell das Zeichen, das wirklich kam?
    var fehler = 0.0
    for i in 0..<n {
      var mx = -R.greatestFiniteMagnitude
      for j in 0..<V { if logits[i * V + j] > mx { mx = logits[i * V + j] } }
      var su: R = 0
      for j in 0..<V { let e = exp(logits[i * V + j] - mx); logits[i * V + j] = e; su += e }
      for j in 0..<V { logits[i * V + j] /= su }
      fehler -= log(Double(max(logits[i * V + ziele[i]], 1e-30)))
    }
    fehler /= Double(n)
    if !lernen { return (logits, fehler) }

    // ── Rückwärts: für jeden Regler ausrechnen, in welche Richtung er gedreht werden muss ──
    for p in alle { for i in 0..<p.g.count { p.g[i] = 0 } }
    var dl = logits
    for i in 0..<n { dl[i * V + ziele[i]] -= 1 }
    let inv = 1 / R(n); for i in 0..<dl.count { dl[i] *= inv }
    let dxf = linearZurueck(xf, dl, n, d, V, wu, bu)
    var dx = normZurueck(dxf, nf, n, lnfG, lnfB)
    var dob = [R](repeating: 0, count: T * dh), dp = [R](repeating: 0, count: T * T), dqb = dob, dkb = dob, dvb = dob
    for l in stride(from: G.L - 1, through: 0, by: -1) {
      let c = cache[l]
      // zweiter Teil der Schicht (Rechnung je Zeichen)
      var dh1 = linearZurueck(c.h1, dx, n, 4 * d, d, w2[l], b2[l])
      for i in 0..<dh1.count { if c.h1[i] <= 0 { dh1[i] = 0 } }
      let dmEin = linearZurueck(c.mEin, dh1, n, d, 4 * d, w1[l], b1[l])
      let dn2 = normZurueck(dmEin, c.n2, n, ln2G[l], ln2B[l])
      for i in 0..<(n * d) { dx[i] += dn2[i] }
      // erster Teil: Aufmerksamkeit
      let dO = linearZurueck(c.o, dx, n, d, d, wo[l], bo[l])
      var dq = [R](repeating: 0, count: n * d), dk = dq, dv = dq
      for b in 0..<B { for h in 0..<H {
        let pOff = (b * H + h) * T * T
        for t in 0..<T { let r = (b * T + t) * d + h * dh; for j in 0..<dh { dob[t * dh + j] = dO[r + j]; qb[t * dh + j] = c.q[r + j]; kb[t * dh + j] = c.k[r + j]; vb[t * dh + j] = c.v[r + j] } }
        for i in 0..<(T * T) { s[i] = c.p[pOff + i] }
        gemm(false, true, T, T, dh, dob, dh, vb, dh, &dp, T)        // dP = dO · Vᵀ
        gemm(true, false, T, dh, T, s, T, dob, dh, &dvb, dh)        // dV = Pᵀ · dO
        for i in 0..<T {
          var su: R = 0
          for j in 0...i { su += dp[i * T + j] * s[i * T + j] }
          for j in 0..<T { dp[i * T + j] = j <= i ? s[i * T + j] * (dp[i * T + j] - su) * skala : 0 }
        }
        gemm(false, false, T, dh, T, dp, T, kb, dh, &dqb, dh)       // dQ = dS · K
        gemm(true, false, T, dh, T, dp, T, qb, dh, &dkb, dh)        // dK = dSᵀ · Q
        for t in 0..<T { let r = (b * T + t) * d + h * dh; for j in 0..<dh { dq[r + j] = dqb[t * dh + j]; dk[r + j] = dkb[t * dh + j]; dv[r + j] = dvb[t * dh + j] } }
      } }
      var da = linearZurueck(c.a, dq, n, d, d, wq[l], bq[l])
      let da2 = linearZurueck(c.a, dk, n, d, d, wk[l], bk[l]), da3 = linearZurueck(c.a, dv, n, d, d, wv[l], bv[l])
      for i in 0..<(n * d) { da[i] += da2[i] + da3[i] }
      let dn1 = normZurueck(da, c.n1, n, ln1G[l], ln1B[l])
      for i in 0..<(n * d) { dx[i] += dn1[i] }
    }
    for i in 0..<n { let t = i % T, ch = idx[i]; for j in 0..<d { tok.g[ch * d + j] += dx[i * d + j]; pos.g[t * d + j] += dx[i * d + j] } }
    return (logits, fehler)
  }

  // Alle Regler ein kleines Stück drehen (Adam)
  func drehen(schritt: Int, rate: Double) {
    let b1 = 0.9, b2 = 0.99
    let k1 = R(1 / (1 - pow(b1, Double(schritt)))), k2 = R(1 / (1 - pow(b2, Double(schritt)))), lr = R(rate)
    // Ableitungen begrenzen (verhindert Ausreißer)
    var norm = 0.0
    for p in alle { for x in p.g { norm += Double(x) * Double(x) } }
    norm = norm.squareRoot()
    let kappe = R(norm > 1 ? 1 / norm : 1)
    for p in alle {
      for i in 0..<p.w.count {
        let g = p.g[i] * kappe
        p.m[i] = R(b1) * p.m[i] + R(1 - b1) * g
        p.v[i] = R(b2) * p.v[i] + R(1 - b2) * g * g
        p.w[i] -= lr * (p.m[i] * k1) / ((p.v[i] * k2).squareRoot() + 1e-8)
      }
    }
  }
}

// ── Daten ──
let argumente = CommandLine.arguments
guard argumente.count >= 3 else { print("Aufruf: minimodell <korpus.txt> <ergebnis.json> [schritte|pruefen] [satzanfaenge.txt]"); exit(1) }
guard let text = try? String(contentsOfFile: argumente[1], encoding: .utf8) else { print("Trainingstext \(argumente[1]) nicht lesbar"); exit(1) }
let zeichenListe = Array(text.unicodeScalars)
var haeufig: [UInt32: Int] = [:]
for z in zeichenListe { haeufig[z.value, default: 0] += 1 }
let vorrat = haeufig.keys.sorted()
var nummer: [UInt32: Int] = [:]
for (i, z) in vorrat.enumerated() { nummer[z] = i }
let daten = zeichenListe.map { nummer[$0.value]! }
let grenze = Int(Double(daten.count) * 0.95) // die letzten 5 % sieht das Modell im Training nie (Kontrolle)
guard daten.count - grenze > 200 else { print("Der Trainingstext ist zu kurz (\(daten.count) Zeichen). Es braucht mindestens rund 5.000 Zeichen, sinnvoll sind ab 300.000."); exit(1) }
func alsText(_ ids: [Int]) -> String { var s = String.UnicodeScalarView(); for i in ids { s.append(Unicode.Scalar(vorrat[i])!) }; return String(s) }

var z = Zufall(s: 20261118)
func stapel(_ G: Groesse, kontrolle: Bool, _ z: inout Zufall) -> ([Int], [Int]) {
  var x = [Int](), y = [Int]()
  for _ in 0..<G.B {
    let a = kontrolle ? grenze + z.bis(daten.count - grenze - G.T - 1) : z.bis(grenze - G.T - 1)
    x += daten[a..<(a + G.T)]; y += daten[(a + 1)...(a + G.T)]
  }
  return (x, y)
}

if argumente.count > 3 && argumente[3] == "pruefen" {
  // Ableitungen gegen Zahlenprobe prüfen: Regler minimal verstellen und Fehleränderung messen
  let G = Groesse(V: vorrat.count, T: 8, d: 16, H: 2, L: 2, B: 3)
  let m = Modell(G, &z)
  // Für die Probe größere Startwerte: Mit den kleinen Trainings-Startwerten sind manche Ableitungen (Aufmerksamkeit)
  // so winzig, dass die Zahlenprobe nur Rundungsrauschen misst.
  for p in m.alle where p.name.hasPrefix("w") || p.name == "tok" || p.name == "pos" { for i in 0..<p.w.count { p.w[i] *= 12 } }
  for p in m.alle where p.name.hasPrefix("b") || p.name.hasPrefix("ln") { for i in 0..<p.w.count { p.w[i] += R(z.normal() * 0.1) } }
  let (x, y) = stapel(G, kontrolle: false, &z)
  _ = m.lauf(x, B: G.B, T: G.T, ziele: y, lernen: true)
  var schlimmste = 0.0
  for p in m.alle {
    let merk = p.g
    var maxAbw = 0.0
    for _ in 0..<6 {
      let i = z.bis(p.w.count), alt = p.w[i], eps: R = 1e-5
      p.w[i] = alt + eps; let f1 = m.lauf(x, B: G.B, T: G.T, ziele: y).fehler
      p.w[i] = alt - eps; let f2 = m.lauf(x, B: G.B, T: G.T, ziele: y).fehler
      p.w[i] = alt
      let probe = (f1 - f2) / (2 * Double(eps)), rech = Double(merk[i])
      let abw = abs(probe - rech) / max(1e-7, abs(probe) + abs(rech))
      if abs(probe) + abs(rech) > 1e-7 { maxAbw = max(maxAbw, abw) }
    }
    schlimmste = max(schlimmste, maxAbw)
    print(String(format: "%@  größte Abweichung %.2e", p.name.padding(toLength: 6, withPad: " ", startingAt: 0), maxAbw))
  }
  print(String(format: "Größte Abweichung insgesamt: %.2e  → %@", schlimmste, schlimmste < 1e-4 ? "Ableitungen stimmen" : "FEHLER in den Ableitungen"))
  exit(schlimmste < 1e-4 ? 0 : 1)
}

// ── Training ──
let schritte = argumente.count > 3 ? Int(argumente[3]) ?? 4000 : 4000
let G = Groesse(V: vorrat.count, T: 96, d: 128, H: 4, L: 4, B: 32)
let modell = Modell(G, &z)
print("Korpus: \(daten.count) Zeichen, \(vorrat.count) verschiedene · Modell: \(modell.regler) Regler (\(G.L) Schichten, Breite \(G.d), sieht \(G.T) Zeichen zurück)")

func schreibe(_ anfang: String, laenge: Int, temperatur: Double, _ zz: inout Zufall) -> String {
  var ids = anfang.unicodeScalars.compactMap { nummer[$0.value] }
  for _ in 0..<laenge {
    let fenster = Array(ids.suffix(G.T))
    let lg = modell.lauf(fenster, B: 1, T: fenster.count).logits
    let off = (fenster.count - 1) * G.V
    var mx = -Double.greatestFiniteMagnitude
    for j in 0..<G.V { mx = max(mx, Double(lg[off + j]) / temperatur) }
    var p = [Double](repeating: 0, count: G.V), su = 0.0
    for j in 0..<G.V { p[j] = exp(Double(lg[off + j]) / temperatur - mx); su += p[j] }
    var r = zz.gleich() * su, wahl = G.V - 1
    for j in 0..<G.V { r -= p[j]; if r <= 0 { wahl = j; break } }
    ids.append(wahl)
  }
  return alsText(ids)
}
func kontrollFehler() -> Double {
  var zz = Zufall(s: 7), su = 0.0
  for _ in 0..<8 { let (x, y) = stapel(G, kontrolle: true, &zz); su += modell.lauf(x, B: G.B, T: G.T, ziele: y).fehler }
  return su / 8
}

// Satzanfänge, die das Modell an jedem Haltepunkt weiterschreibt: eine Zeile je Satzanfang in satzanfaenge.txt
var anfaenge = ["Zum Abendessen gibt es heute", "Künstliche Intelligenz ist", "Ein Sprachmodell"]
if argumente.count > 4, let s = try? String(contentsOfFile: argumente[4], encoding: .utf8) {
  let zeilen = s.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty && !$0.hasPrefix("#") }
  if !zeilen.isEmpty { anfaenge = zeilen.map { $0.precomposedStringWithCanonicalMapping } }
}
for a in anfaenge {
  let fremd = Set(a.unicodeScalars.filter { nummer[$0.value] == nil }.map { String($0) })
  if !fremd.isEmpty { print("Hinweis: „\(a)“ enthält Zeichen, die im Trainingstext nicht vorkommen (\(fremd.sorted().joined(separator: " "))). Das Modell lässt sie weg.") }
}
let haltepunkte: Set<Int> = [0, 10, 30, 60, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, schritte]
var staende: [[String: Any]] = []
var verlauf: [[String: Any]] = []
let start = Date()
var gleitend = 0.0
for schritt in 0...schritte {
  if haltepunkte.contains(schritt) {
    let sek = Date().timeIntervalSince(start)
    let kf = kontrollFehler()
    var proben: [String: String] = [:]
    for a in anfaenge { var zz = Zufall(s: 4711); proben[a] = schreibe(a, laenge: 160, temperatur: 0.7, &zz) }
    staende.append(["schritt": schritt, "sekunden": (sek * 10).rounded() / 10, "fehlerKontrolle": (kf * 1000).rounded() / 1000, "gelesen": schritt * G.B * G.T, "proben": proben])
    print(String(format: "\n── Schritt %d · %.0f s · Fehler (Kontrolle) %.3f ──", schritt, sek, kf))
    for a in anfaenge { print("  " + proben[a]!.replacingOccurrences(of: "\n", with: " ")) }
    fflush(stdout)
  }
  if schritt == schritte { break }
  let (x, y) = stapel(G, kontrolle: false, &z)
  let f = modell.lauf(x, B: G.B, T: G.T, ziele: y, lernen: true).fehler
  // Lernrate: kurz anlaufen, dann langsam abklingen
  let anteil = Double(schritt) / Double(schritte)
  let rate = schritt < 100 ? 2e-3 * Double(schritt + 1) / 100 : 2e-4 + (2e-3 - 2e-4) * 0.5 * (1 + cos(Double.pi * anteil))
  modell.drehen(schritt: schritt + 1, rate: rate)
  gleitend = schritt == 0 ? f : 0.98 * gleitend + 0.02 * f
  if schritt % 50 == 0 { verlauf.append(["schritt": schritt, "fehler": (gleitend * 1000).rounded() / 1000]) }
}
let ergebnis: [String: Any] = [
  "datum": ISO8601DateFormatter().string(from: Date()).prefix(10).description,
  "korpus": ["zeichen": daten.count, "verschiedeneZeichen": vorrat.count],
  "modell": ["regler": modell.regler, "schichten": G.L, "breite": G.d, "koepfe": G.H, "kontext": G.T, "einheit": "Zeichen"],
  "training": ["schritte": schritte, "stapel": G.B, "sekunden": (Date().timeIntervalSince(start) * 10).rounded() / 10, "zufallNachVorrat": (log(Double(G.V)) * 1000).rounded() / 1000],
  "temperatur": 0.7, "staende": staende, "verlauf": verlauf,
]
if argumente[2] != "-" {
  try! JSONSerialization.data(withJSONObject: ergebnis, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: argumente[2]))
  print("\n→ \(argumente[2])")
}
