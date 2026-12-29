# Vier Schritte und weniger anfängliche Rückkopplung

Die im [Entwicklungsversuch](dialog-roles-timing.md) gewählte
Einstellung löst auf zehn neuen Startgraphen 23 von 60 vollständigen
Paaren statt 10. Das [Protokoll](dialog-roles-timing-check-protocol.md)
verlangte zwölf zusätzliche Paare und Verbesserungen bei acht von
zehn Starts. Das erste Ziel gelingt mit +13, das zweite wird mit
sieben positiven und drei unveränderten Starts verfehlt. Nur ein
Start erreicht vier vollständige Paare. Das absolute Ziel waren acht
solche Starts. Die Paaraufteilung wurde für jeden Graphen neu gezogen.

## Entscheidungen ohne Unterbrechung

Alle sieben Bedingungen lösen 360 von 360 bekannten Einzelfällen.
Die erste Stelle wird zunächst ohne Zahl geprüft (nach 120 Updates).
Nach 2.040 Updates prüfen wir dasselbe und die Auswahl mit Zahl.
Alle Vergleiche betreffen getrennt trainierte Modelle.

| Schritte | M anfangs | Zell-Gate | schnelle Spur | erste /120 | erhalten /120 | mit Zahl /240 | beide /120 | alle vier /60 |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 3 | 0,65 | ja | ja | 120 | 112 | 158 | 40 | 10 |
| 3 | 0,30 | ja | ja | 120 | 120 | 165 | 45 | 15 |
| 4 | 0,65 | ja | ja | 120 | 112 | 176 | 57 | 14 |
| 4 | 0,30 | ja | ja | 120 | 117 | 186 | 66 | 23 |
| 4 | 0,30 | aus | ja | 86 | 61 | 139 | 30 | 3 |
| 4 | 0,30 | ja | aus | 120 | 117 | 185 | 65 | 23 |
| 4 | 0,30 | aus | aus | 87 | 61 | 138 | 31 | 3 |

* Die Absenkung des anfänglichen Koeffizienten bringt bei drei
  Schritten fünf und bei vier Schritten neun zusätzliche vollständige
  Paare. Der vierte Schritt erhöht den Aufwand um ein Drittel.
* Bei vier Schritten und M = 0,30 erreicht das Zell-Gate 23
  vollständige Paare gegenüber drei ohne Zell-Gate. Die Differenz
  ist in beiden Bedingungen mit und ohne schnelle Spur gleich.
  Das Gate wird auf allen Zellen einschließlich Rezeptoren und
  Ausgaben trainiert. Der Ort seiner Wirkung ist damit noch offen.
* Einzelwerte nach Start 16480–16489, zuerst die Referenz und
  dann die ausgewählte Einstellung. `1 0 1 3 1 2 0 0 2 0` und
  `1 2 3 4 3 2 2 2 2 2`.

## Eingriffe unmittelbar vor dem letzten Reiz

Je 240 Einzelentscheidungen. Die Spalte „kein Schreiben“ deaktiviert
Schreibvorgänge für die gesamte Prüfung. Die beiden letzten Spalten
zählen zusätzliche neuronale Schritte ohne Reiz.

| Schritte / M / Mechanismen | Spur gelöscht | Zellen gelöscht | beide gelöscht | kein Schreiben | +6 | +24 |
|---|---:|---:|---:|---:|---:|---:|
| 3 / 0,65 / beide | 158 | 40 | 40 | 158 | 50 | 34 |
| 3 / 0,30 / beide | 165 | 40 | 40 | 165 | 78 | 35 |
| 4 / 0,65 / beide | 176 | 40 | 40 | 176 | 100 | 45 |
| 4 / 0,30 / beide | 186 | 40 | 40 | 186 | 109 | 45 |
| 4 / 0,30 / Spur | 139 | 36 | 36 | 138 | 55 | 38 |
| 4 / 0,30 / Zell-Gate | 185 | 40 | 40 | 185 | 108 | 44 |
| 4 / 0,30 / keine | 138 | 36 | 36 | 138 | 60 | 37 |

In allen sieben Varianten fällt die Zahl vollständig gelöster
Paare schon nach sechs Schritten auf null. Die schnelle Spur
trägt in dieser Einstellung keinen erkennbaren Vorteil. Die
Messung erfasst weder eine andere Schreibregel noch längere
Trainingsfolgen mit Zwischenreizen.

## Aufwand

70 Läufe mit jeweils 2.040 Updates, 24.480 Zielen und 72.000
Übergängen. 143,36 CPU-Sekunden zusammen, bis zu 53.964 KiB
RSS je Prozess. 280 Exporte und 30.240 wiederholte Generierungen
mit maximalem Logit, 1,81 CPU-Sekunden und bis zu 56.076 KiB.
Das [Archiv](dialog-roles/time-check.json.gz) speichert die
ursprünglichen Messwerte, Zeitreihen und Prüfantworten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_check.py docs/benchmarks/dialog-roles/time-check.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_check.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~
