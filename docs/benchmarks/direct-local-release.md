# Lokales Lernen mit der übertragenen Quellaktivität

Bei der Entscheidung zwischen zwei Farben schaffen **13 von 20 Netzen**
alle vier Eingaben unter beiden gegensätzlichen Zuordnungen. Bei derselben
Einstellung mit roher Aktivität schaffen es vier. Damit hilft das
Übertragungssignal nach dem [festgelegten Kriterium](direct-local-release-protocol.md).
Die strengere Vorgabe von 16 zuverlässigen Graphen bleibt offen.

## Lokale Regel

Die bestehende Übertragung liefert pro Gewichtseinheit vor einer
kurzfristigen Spur u = x · sigmoid(−2 + 16x). Wir verwenden u anstelle
der rohen Aktivität x für die lokale Auswahl und Korrektur von Kontakten.
Der übrige Vorwärtslauf bleibt identisch. Bei einer fehlenden Verbindung
lässt sich u bereits aus der möglichen Quelle bestimmen. Weder ein
trainierbarer Lesekopf noch Antwortklassen sind für die Regel erforderlich.
Die späteren Worte liefern den Lernreiz über die zugehörigen Eingabezellen.

Sechs Auswahlgraphen, 24 Profile, jeweils zwei Zuordnungen. Die beste
Einstellung verwendet u, beide Skalen 0,5, Lernrate 0,003, 1.024
Durchgänge und damit 12.288 Übergänge. Auf diesen sechs Graphen
gelingen 48 von 48 Folgen. Auch kürzere Versuche erreichen hier 48,
die gemittelte Wahrscheinlichkeit entscheidet die Wahl.

## Unabhängige Prüfung auf 15802 bis 15821

| Variante | Richtige Folge / 160 | Vollständige Zuordnungen / 40 | Beide Zuordnungen / 20 | Mittlere Wahrscheinlichkeit |
|---|---:|---:|---:|---:|
| u, gewählte Skalen und Dauer | 147 | 28 | 13 | 0,9000 |
| x, gewählte Skalen und Dauer | 118 | 11 | 4 | 0,6954 |
| u, bisherige Skalen und Dauer | 104 | 12 | 4 | 0,6448 |
| x, bisherige Skalen und Dauer | 83 | 2 | 1 | 0,5138 |
| Zufällige Quellwahl | 58 | 1 | 0 | 0,3476 |
| Erregende Kontakte gesperrt | 0 | 0 | 0 | 0,0016 |
| Hemmende Kontakte gesperrt | 90 | 6 | 2 | 0,5452 |
| Grundströme gelöscht | 112 | 9 | 4 | 0,6883 |
| Bildung kurzfristiger Spuren im Test gesperrt | 147 | 28 | 13 | 0,8997 |
| Hemmende Quellen vertauscht, Mittel von vier | 62,5 | 3,75 | 0,75 | 0,3794 |

Mit den gewählten Parametern gewinnt u gegenüber x auf 14 Graphen und
verliert auf einem, fünf bleiben gleich. Die 29 zusätzlichen richtigen
Folgen übertreffen die Vorgabe von 16. Bei den früheren Skalen c = 1
und a = 0,5 und 256 Durchgängen sind es nur elf gewonnene Graphen und
21 zusätzliche Folgen. Der Vergleich zwischen diesen beiden Zeitpunkten
ändert zugleich c. Er isoliert die Dauer nicht.

Alle Interventionen beziehen sich auf die gewählte Variante. Gegen den
Durchschnitt der vier Permutationen gewinnt die unveränderte Belegung
auf allen 20 Graphen, im Mittel um 0,52054 bei der Wahrscheinlichkeit
der ganzen Folge. Der Temperaturfaktor 0,09375 ist derselbe wie im
[ersten Versuch](direct-local-switch-protocol.md). Die freie Entscheidung
verwendet das eindeutige Maximum über alle fünf Neuronen.

## Grenzen und Interpretation

Elf Farbverwechslungen und zwei vorzeitige Punkte. Bei fünf Starts
(15804, 15807, 15810, 15816, 15820) scheitern beide Zuordnungen an
derselben Eingabe. In allen 40 trainierten Modellen ist der mittlere
Vorsprung über die vier Farbentscheidungen positiv. Eine positive
mittlere Wechselwirkung allein gestattet einzelne falsche Entscheidungen.
Alle vier Eingaben waren im Training enthalten.

[Lean](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Development/MixedRecruitment.lean)
zeigt für zwei Empfänger mit ausgeglichenem Differenzsignal ±2d und
sonst gleicher Antwort eine exakte Beziehung. Die Differenz ihrer
zentrierten Produktsummen für eine gemeinsame Quelle ist
2d · (x₀₀ − x₀₁ − x₁₀ + x₁₁). Für additive Anregungen 0, a, b, a+b
verschwindet sie. Bei a, b und Steigung positiv wird sie nach der
sigmoidalen Übertragung für d > 0 strikt positiv. Das ist eine
hinreichende Bedingung für unterschiedliche lokale Evidenz. Tatsächliche
Rückkopplung, andere Antwortanteile und Rangabstände können die
Quellwahl verändern. Der Beweis garantiert keine Lernkonvergenz.

## Reproduktion

[Auswahlkurven](direct-local-release/curves) mit 288 Prozessen,
1.082,35 CPU-Sekunden und maximal 19.344 KiB RSS je Prozess.
[Prüfung](direct-local-release/confirmation) mit 160 Prozessen,
556,90 CPU-Sekunden und maximal 21.576 KiB RSS.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_release.py
python3 -B docs/benchmarks/tools/direct_local_release.py --collect /tmp/new-local-release
~~~
