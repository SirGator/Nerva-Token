# Eine ausführbare Demo mit festen Wortneuronen

Die Demo trainiert das direkte Modell mit 1.024 synthetischen
Geschichten aus dem [Datenvergleich](direct-data.md) und speichert
den Graphen ohne Optimierer zusammen mit den 135 Wort- und
Satzzeichen-IDs. Ein geladenes Modell kann seine Aktivität und
kurzzeitigen Synapsenspuren verändern. Gewichte, Portzuordnung und
Zellparameter bleiben während der Ausgabe fest.

## Ausprobieren

Im Token-Repository mit dem benachbarten Framework-Verzeichnis
`../NERVA` ausführen. Die Demo benötigt keine Buchdateien.
Der Trainingsbefehl legt eine neue Datei an.

```bash
cargo build --locked --release --example neural_signal --features checkpoint
demo=target/release/examples/neural_signal
"$demo" --train-stories geschichten.nvt 13601
"$demo" --complete geschichten.nvt "Ida sitzt auf der Mauer. Draußen ruht ein Hund"
"$demo" --complete geschichten.nvt "Ida sitzt auf der Mauer. Draußen ruht ein Kater"
"$demo" --vocabulary geschichten.nvt
```

Die erste Zeile der freien Fortsetzung beginnt jeweils mit dem Punkt
hinter dem Tier. Für Start 13601 ergibt die direkte Wahl der jeweils
größten Ausgabeaktivität:

> Ida sitzt auf der Mauer. Draußen ruht ein Hund. Auf dem Weg raschelt Laub. Jetzt bellt er.
>
> Ida sitzt auf der Mauer. Draußen ruht ein Kater. Auf dem Weg raschelt Laub. Jetzt miaut er.

`--complete DATEI TEXT [ANZAHL [TEMPERATUR TOP_P SEED]]` akzeptiert
optionale Stichprobenparameter. Ohne Angabe erzeugt die Demo höchstens
32 neue Tokens und stoppt am Satzfolgenende. Eine leere Zeichenkette
startet mit dem Anfangssymbol. Groß- und Kleinschreibung zählen.
Unbekannte Wörter führen zu einer Fehlermeldung. Die Zuordnung von
Wörtern zu IDs ist die einzige Verarbeitung des Inhalts vor dem Netz.

## Reproduzierbarkeit und Vielfalt

Alle **384** Ausgaben der drei neu trainierten und dann geladenen
Graphen stimmen bei größter Aktivität mit den bisherigen
[freien Fortsetzungen](direct-data-test-free.tsv) überein. Bei
Stichproben ist die Zufallsquelle von der neuronalen Dynamik
getrennt. Es gibt keine Grammatikmaske, Wiederholungsstrafe oder
Suche nach einer passenden Fortsetzung. Alle Verfahren verwenden
dieselben 128 Eingaben pro Netz. Das Ziehen verwendet Seed
13900 plus Zeilennummer. Die Spalte Paare fordert zwei gültige
Fortsetzungen zum selben Rahmen.

| Wahl | Gültig / 384 | Richtiges Verb / 384 | Paare / 192 | Verschiedene gültige Zwischensätze je Start |
|---|---:|---:|---:|---|
| Größte Aktivität | 384 | 384 | 192 | 2, 4, 3 |
| Volle Verteilung | 127 | 260 | 18 | 12, 14, 13 |
| Top-p 0,95 | 201 | 295 | 50 | 14, 14, 14 |
| Top-p 0,90 | 247 | 314 | 80 | 14, 13, 14 |
| Top-p 0,80 | 305 | 341 | 121 | 12, 14, 13 |
| Temperaturfaktor 0,7 | 280 | 340 | 98 | 15, 14, 15 |

[Alle erzeugten Folgen](direct-stories.tsv) · [Ressourcen](direct-stories-resources.tsv)

Der erste Vergleich ist explorativ. Ein Graph belegt als Datei
1.084.082 Bytes. Die drei Trainingsprozesse benötigten je 83 bis
84 Sekunden einschließlich Auswertung und Export, die anschließende
Prüfung je rund acht Sekunden. Die Laufzeit hängt von der Auslastung
des Rechners ab.

```bash
python3 -B docs/benchmarks/tools/direct_stories.py neue-demo \
  --archive docs/benchmarks/direct-stories.tsv
```

## Folgeversuch

Wir testen engeres Top-p bei Temperaturfaktor eins mit 0,2, 0,35,
0,5, 0,6 und 0,7 auf den 64 Validierungsfolgen der drei Modelle.
Bei vier Ziehungen pro Eingabe fordern wir mindestens 95 Prozent
gültige Fortsetzungen insgesamt. Unter diesen Optionen wählen wir
die größte mittlere Zahl unterschiedlicher gültiger Zwischensätze
pro Modell und Durchgang, bei Gleichstand die höhere Zahl gültiger
Ausgaben und dann das kleinere p. Falls alle die Hürde verfehlen,
entscheidet die Zahl gültiger Ausgaben vor der Vielfalt. Wir prüfen
die Auswahl mit acht weiteren Ziehungen pro Testeingabe auf den
bereits bekannten 128 Präfixen. Die Modellgewichte bleiben identisch.

## Engere Stichprobenauswahl

| Top-p | Gültig / 768 | Passendes Verb / 768 | Gültige Paare / 384 | Mittlere Zahl verschiedener Zwischensätze |
|---|---:|---:|---:|---:|
| 0,20 | 767 | 768 | 383 | 4,50 |
| 0,35 | 763 | 765 | 379 | 6,58 |
| 0,50 | 742 | 760 | 359 | 10,17 |
| 0,60 | 708 | 743 | 328 | 11,58 |
| 0,70 | 670 | 719 | 293 | 12,17 |

Die Auswahlregel ergibt **Top-p 0,50**. In der anschließenden
Prüfung sind 2.954 von 3.072 Folgen gültig (96,16 %). In 3.020
stimmt das Tierverb (98,31 %). Für 1.420 von 1.536 Paaren stimmen
beide kompletten Fortsetzungen. Die Zahl verschiedener gültiger
Zwischensätze liegt in den 24 Durchgängen zwischen zehn und 13,
im Mittel bei 11,83. Wiederholte Ziehungen auf denselben Eingaben
sind keine unabhängigen neuen Generalisierungsfälle. Die Summe
der 84 Prozesslaufzeiten ist 70,39 Sekunden bei einem höchsten
Speicherwert von 26.344 KiB RSS.

[Alle Durchgänge](direct-diversity.tsv) · [Auswahl und Prüfung](tools/direct_diversity.py)

```bash
target/release/examples/neural_signal --complete geschichten.nvt \
  "Ida sitzt auf der Mauer. Draußen ruht ein Hund" 12 1 0.5 16002
python3 -B docs/benchmarks/tools/direct_diversity.py neue-demo \
  --archive docs/benchmarks/direct-diversity.tsv
```

Dieser Beispiel-Seed ergibt mit Start 13601 die Fortsetzung
„Es riecht nach frischem Heu. Sofort bellt er.“ Für höchste
Zuverlässigkeit in dieser Testwelt bleibt die größte Aktivität
die bessere Wahl.
