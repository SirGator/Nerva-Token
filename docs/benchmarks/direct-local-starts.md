# Zwei Sätze pro Verlauf schließen die Startlücke in der kleinen Wortwelt

Nach der gleichen lokalen Entwicklung und derselben Zahl gelernter
Übergänge löst das direkte Netz **alle vier Aufgaben auf allen
20 neuen Grundgraphen** bei beiden Verbzuordnungen. Die unabhängige
Prüfung umfasst 320 Einzelstarts je Aufgabe und 10.240 Folgen je
fortlaufender Aufgabe. Es gibt keine erzwungene Auswahl und keine
Anpassung der Ausgänge während der Generierung.

**Bei zufälligem Ziehen gemäß der Modellverteilung sind aus Ruhe im
Mittel 67,92 % der Sätze gültig.** Die fehlerfreie Wahl der jeweils
größten Aktivität gilt für diese eng begrenzte Aufgabe. Die
Wahrscheinlichkeiten lassen noch erheblichen Spielraum.

## Was geändert wurde

[Versuchsplan](direct-local-starts-protocol.md). Nach 64 Epochen
lokaler Entwicklung folgen 128 gemeinsame Aktualisierungen und 64
zur Feinabstimmung am [selben Graphen](direct-local-joint.md).
Die Auswahl auf den sechs Graphen 16364 bis 16369 umfasst neun
Varianten mit nur geübten Wortpaaren. Bei Gruppenlänge eins gelingen
für die drei Gewichte 1, 2 und 4 stets alle 96 freien Starts, im
freien Strom jedoch nur 19, 74 und 38 von 3.072. Bei Gruppenlänge
vier gelingen 80, 95 und 96 freie Starts. Mit zwei Sätzen je Verlauf
lösen alle Gewichte sämtliche Aufgaben. Nach den Gleichstandsregeln
gewinnen **zwei Sätze und einfaches Gewicht**. Damit gibt es für die
Prüfung nur einen Unterschied zur Referenz. Eine eigene Wirkung der
Fehlergewichtung auf neue Graphen ist hier nicht geprüft.

Die 24 Sätze je gemeinsamer Aktualisierung bilden jetzt zwölf Gruppen.
Von 84 Übergängen haben wie bisher 72 ein Lernziel. Bei vier Sätzen
sind es 72 von 90. Die geänderte Gruppierung verändert neben der
Starthäufigkeit die Länge der Rückpropagation und die Zahl der
verarbeiteten Punkte. Die Gesamtheit dieser Effekte wird gemessen.

## Bestätigung auf 16370 bis 16389

Aus Ruhe geben wir entweder ein Tier oder das zuvor ausgeschlossene
Paar aus Tier und Modalverb vor. Im Strom dienen diese Vorgaben nur
als Beginn des nächsten Satzes. Eigene Ausgaben werden unmittelbar
im selben Netz weiterverarbeitet. Jeder Satz muss in der richtigen
Reihenfolge ein gültiges Modalverb, das passende Tierverb und den
Punkt enthalten. Weitere Details in der [Startprüfung](direct-local-onset.md).

| Bedingung | Tier / 320 | Paar / 320 | Strom ab Tier / 10.240 | Strom ab Paar / 10.240 |
|---|---:|---:|---:|---:|
| Zwei Sätze nach 192 Epochen | 303 | 320 | 10.234 | 10.240 |
| Zwei Sätze nach 256 Epochen | 320 | 320 | 10.240 | 10.240 |
| Vier Sätze nach 256 Epochen | 247 | 320 | 10.231 | 10.240 |
| Zufallsquellen bei gleicher Polarität | 306 | 320 | 10.238 | 10.240 |
| Keine neuen Kurzzeitspuren | 320 | 320 | 10.240 | 10.240 |
| Neue E gesperrt | 1 | 3 | 102 | 131 |
| Neue I gesperrt | 320 | 320 | 10.208 | 10.202 |

Die 73 zusätzlichen Starts verteilen sich auf 18 Graphen. Der mittlere
Zuwachs beträgt 22,81 Prozentpunkte, deskriptives 95-%-Intervall
17,50 bis 28,13 durch Wiederziehung ganzer Graphen. Alle Kriterien für
die Gruppierung sind erfüllt. Beim Vergleich in den beiden Strömen
erfüllt nur die Sperre der neuen erregenden Kontakte die Vorgabe
für einen Beitrag. Die Quellwahl gewinnt zwei Folgen auf zwei Graphen,
die neuen hemmenden Kontakte 70 Folgen auf zwei Graphen.

## Wie viel Wahrscheinlichkeit liegt auf richtigen Sätzen?

Für jeden der acht Tiernamen x summieren wir über die vier Modalverben
m, mit zugeordnetem Tierverb v. Jede der drei Wahrscheinlichkeiten
verwendet den vollständigen Nenner aus allen 21 Ausgängen. Die
Ausgangstemperatur bleibt bei 0,125.

    P(gültig | x) = Summe über m von P(m | x) P(v | x,m) P(Punkt | x,m,v)

Unter „ab Paar“ zählt die bedingte Wahrscheinlichkeit der beiden
richtigen Fortsetzungen nach dem ausgelassenen Paar. Die letzten
Spalten messen den mittleren Verlust in natürlichen Logarithmen für
die drei bekannten Ziele bei Einzelstart, je Position.

| Bedingung | Modalverb | Gültig ab Tier | Ab Paar | Verlust Modalverb / Tierverb / Punkt |
|---|---:|---:|---:|---|
| Zwei Sätze | 74,62 % | 67,92 % | 88,84 % | 1,499 / 0,081 / 0,013 |
| Vier Sätze | 57,39 % | 50,57 % | 85,01 % | 1,785 / 0,105 / 0,021 |
| Zufallsquellen | 56,81 % | 47,63 % | 81,89 % | 1,920 / 0,151 / 0,030 |
| Schreiben aus | 74,62 % | 67,92 % | 88,84 % | wie zwei Sätze bei regulärem Schreiben |
| Neue E gesperrt | 36,28 % | 0,27 % | 0,72 % | 2,345 / 3,169 / 1,587 |
| Neue I gesperrt | 73,90 % | 62,87 % | 82,26 % | 1,527 / 0,137 / 0,022 |

Die Quellwahl gewinnt bei der Wahrscheinlichkeit ab Tier 20,29
Prozentpunkte, die neue Hemmung 5,05. Diese nachträglichen Vergleiche
fallen auf allen 20 Graphen positiv aus. Eine unabhängige Prüfung
soll klären, wie früh diese Unterschiede entstehen. Die Benennung
der Tiere und auch die ausgelassenen Zuordnungen bilden nur eine
kleine kombinatorische Testwelt.

## Reproduktion

[Wortfolgen, Kontakte, Logits und Prozessdaten](direct-local-starts).
108 Auswahlprozesse mit 445,32 CPU-Sekunden, 120 Prüfprozesse mit
605,88. Maximaler RSS pro Prozess 20.744 bzw. 22.984 KiB. Der Prüfer
berechnet die regulären Trainingsverluste aus den Präfixen neu.
Bei der Schreibpause gilt der unveränderte Verlust vor dem Eingriff.
Die Vollverteilung wird nur für die spätere Prüfung aus Ruhe erfasst.

~~~sh
cargo build --release --example neural_signal --locked --features checkpoint
python3 -B docs/benchmarks/tools/test_direct_local_starts.py
python3 -B docs/benchmarks/tools/direct_local_starts.py
python3 -B docs/benchmarks/tools/direct_local_starts.py --collect /tmp/new-starts --jobs 7
p=target/release/examples/neural_signal
"$p" --local-pairing transfer stories onset flow joint 16370 0 starts/2/1 joint save /tmp/two.nvt
printf 'Hunde\nKatzen\n' | "$p" --stream-words /tmp/two.nvt signed 3
~~~
