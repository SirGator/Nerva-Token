# Dateneffizienz und freie Satzqualität

## Umfang und Reihenfolge

In den bisherigen Sprachläufen kommen dieselben 256 Beispiele
16-mal vor. Wir prüfen, wie sich mehr verschiedene Trainingsfolgen
bei genau 4.096 verarbeiteten Folgen auswirken. Jede Folge hat 23
Tokens und 22 Ziele. Der Phasenwechsel bleibt bei 256 und 512 der
insgesamt 1.024 Updates. Zur Auswahl arbeiten wir nur mit der
Validierung, 64 Folgen je Korpus und Seed 13501.

| Verschiedene Folgen | Durchgänge | Ziele pro Durchgang |
|---:|---:|---:|
| 256 | 16 | 5.632 |
| 1.024 | 4 | 22.528 |
| 2.048 | 2 | 45.056 |

Die kleineren Trainingsmengen sind Präfixe der größeren. Die Bücher
verwenden weiter dieselben 135 BPE-Einträge aus den ersten 8.192
normalisierten Trainingszeichen. Alle weiteren Trainingsausschnitte
kommen aus demselben Werk. Das Aufteilen nach Werk und der Startoffset
bleiben unverändert. Wir berichten sowohl die Gesamtzahl verarbeiteter
Ziele als auch den gestiegenen Bedarf an verschiedenen Trainingsdaten.
Die Schätzung erfasst zugleich eine andere Häufigkeit von Wiederholungen
und den geänderten Mini-Batch-Verlauf.

## Suche

Wir prüfen die regionale Verdrahtung broad in den Geschichten mit
Einzelbias, Lernrate 0,004 oder 0,008, Gewichtsfaktor 1 oder 2 und
Temperatur 0,08 oder 0,125. Für Prosa vergleichen wir seed und broad
mit geteiltem oder einzelnem Bias sowie zwei Einstellungen für
Startfaktor und Temperatur (1 und 0,125 oder 3 und 0,02) bei Lernrate
0,004. Damit entstehen je Korpus 24 Läufe.

Wir bewerten die synthetischen Geschichten durch drei Messungen.
Erstens zählen wir vollständige freie, grammatisch gültige
Fortsetzungspaare nach der [H103-Regel](h103-protocol.md).
Zweitens messen wir die Tierverbpaare unter erzwungenem Satzrahmen.
Drittens zählen alle 1.408 nächsten Tokens zur NLL. Als
Auswahlregel nehmen wir das Maximum an gültigen freien Paaren bei
mindestens 28 von 32 korrekten Tierpaaren unter Vorgabe. Bei Gleichstand
gewinnt die niedrigere NLL. Falls kein Modell die Mindestzahl erreicht,
entscheidet erst die Zahl der vorgegebenen Paare, dann die freie
Paarzahl und dann die NLL. Für Prosa zählt die niedrigste NLL.
Die drei Datenmengen der jeweiligen Gewinnerkonfiguration werden
im Anschluss unabhängig auf zuvor ungenutzten Ausschnitten und mit
neuen Initialisierungen verglichen.

## Kontrolle der Datensätze

Beim ersten Erweitern brach die Prüfung mit einer doppelten Passage
im Trainingsbuch ab. Für den vollständigen Durchlauf überspringen
wir im Training die zweite und jede weitere identische, dekodierte
23-Token-Folge. Die Reihenfolge der übrigen Passagen bleibt erhalten.
In Validierung und Test führt jedes Duplikat weiter zum Abbruch.
Ein Test mit den drei Originaldateien vergleicht Vokabular,
Trainingspräfixe und die ursprünglichen Evaluationsblöcke exakt.

```sh
NERVA_PROSE_DIR=../../Messungen/token-text/gutenberg-prose cargo test --locked --release --example neural_signal -- --include-ignored
python3 -B docs/benchmarks/tools/direct_signal.py --volumes --jobs 10
```

## Bestätigung nach der Auswahl

Wir frieren pro Korpus Gewichtsfaktor, Temperatur, Lernrate, Bias und
Graph aus der Auswahl ein. Wir vergleichen alle drei Trainingsmengen
mit den neuen Netzstarts 13601, 13602 und 13603. Beim Buchtest
überspringen wir die bereits verwendeten 64 Ausschnitte und messen die
nächsten 256. Die getrennten Häufigkeitskontrollen übernehmen die
Glättung aus H101 und zählen jedes Trainingsbeispiel einmal.

Im Geschichtentest verwenden wir 64 neue Paare aus den Testfolgen ab
Index 320. Wir schließen sämtliche Eingabepräfixe bis einschließlich
Tier aus den 2.048 Trainingsfolgen, der Validierung und den ersten
320 Testfolgen aus. Wir behalten beide Alternativen eines Paares,
fordern 128 verschiedene Präfixe und 16 Vorkommen pro Tier. Die
feste Auswahl mit Seed 13600 sieht keine Modellausgaben. Alle
18 Läufe verwenden dieselben Testdaten pro Korpus. Die freie
Generierung läuft nach dem letzten Eingabetoken ohne Vorgabe bis zum
Satzende oder maximal zwölf weitere Tokens. Die zusätzliche Messung
ohne synaptisches Schreiben betrifft nur die vorgegebenen Folgen.
