# H87–H93 · Skalierung und Dateneffizienz

Die Forschungsphase überträgt die kontextabhängige Fast-Dynamik von
H85 und H86 auf eine Million Neuronen. Ressourcenmessung,
Generalisierung, Datenorganisation und Datenauswahl laufen parallel.
Für Qualitätsmessungen bleiben unabhängige Testgeschichten reserviert.
[Ausgangspunkt H86](h86.md)

| Stufe | Neuronen | Synapsen |
|---|---:|---:|
| Referenz | 256 | 4.096 |
| S1 | 1.000 | 16.000 |
| S2 | 10.000 | 160.000 |
| S3 | 50.000 | 800.000 |
| S4 | 100.000 | 1.600.000 |
| S5 | 250.000 | 4.000.000 |
| S6 | 500.000 | 8.000.000 |
| S7 | 1.000.000 | 16.000.000 |

## Hypothesen und Vergleichsbedingungen

| ID | Hypothese | Vergleich |
|---|---|---|
| H87 | Größere Netze generalisieren mit derselben lokalen Dynamik besser | Ausgelassene Kombinationen, gleiche Daten und gesonderte Kontrolle der Eingabe und Auslese |
| H88 | Die Reihenfolge beeinflusst den Fähigkeitsgewinn pro Token | Identische Trainingsbeispiele einschließlich Wiederholungen, verschiedene Reihenfolgen |
| H89 | Adaptive Auswahl senkt die für ein Qualitätsziel nötige Trainingsmenge | Zufallsauswahl, feste Kriterien und adaptive Auswahl bei gleicher Zahl gelernter Tokens |
| H90 | Kausal zusammenhängende Daten verbessern kontextabhängige Generierung | Dieselben Ereignisse mit und ohne ihre kausale Abfolge |
| H91 | Kontrastierende Beispiele verbessern kompositionelle Generalisierung | Beispiele mit entscheidendem Unterschied gepaart oder unabhängig präsentiert |
| H92 | Die stärkste Datenstrategie hängt von der Netzgröße ab | Dieselben Strategien an mindestens zwei Größen kreuzen |
| H93 | NERVA erreicht gleiche Qualität mit weniger Daten als geeignete Referenzmodelle | Gemeinsame Aufgabe, Tokenizer, Datensplits und vorab festgelegtes Qualitätsziel |

Der erste Pilot prüft H87, H88 und H89. Für H90 bis H93 werden eigene
Kontrollen benötigt. Die Änderung der Parametermenge, Eingabebreite und
Auslesebreite gehört zum bestehenden Skalierungspfad. Weil H86 die
Sensitivität gegenüber der Auslese zeigte, protokollieren wir die
jeweils sichtbaren Merkmale und die Eingabestärke in den Qualitätsläufen.

## Ressourcenmessung

Jede Stufe verwendet vier Schichten, Grad 16, vier Ticks je Eingabereiz,
36 Vokabulareinträge und dieselbe Initialisierungsregel mit Seed 12201.
Wir messen den seriellen CPU-Pfad mit den Fast-Schreibparametern aus H85.
Jede Messung startet mit einer eigenen Modellinitialisierung. Zwischen
den 79 Eingabetokens des Vorwärtstests bleibt der Zustand erhalten.
Nach jedem Token projiziert der reguläre Token-Kopf auf das Vokabular.
Die Eingabe enthält 64 Zwischentokens und die ersten sechs Tokens der
richtigen Fortsetzung. Die Qualitätsmessung der freien Generierung läuft
gesondert.

Ein technischer Trainingslauf verwendet die ersten 16 Tokens derselben
Folge, eine Gradientenberechnung und einen Optimiererschritt. Die
Zielfunktion für diesen Lauf ist die halbe mittlere quadrierte Aktivität
am Ende der Folge. Das Eingabereplay und der vorhandene Fast-Backward
sind in der Zeit des Optimiererschritts enthalten. Die zusätzliche
Vorwärtsmessung vor und nach ihm zeigt, welche Aktivität die Folge
erzeugt. Die Messung erfasst weder ein vollständiges Sprachtraining
noch GPU-Durchsatz.

Wir erfassen Initialisierungszeit, Vorwärtszeit, Zahl lokaler
Schreibereignisse pro Kante, größte neuronale Amplitude an Tokengrenzen,
RMS der Endaktivität, belegte und begrenzte Spuren und Prozessspitze
des residenten Hostspeichers. Die Prozessspitze kann beim Aufbau, bei
der Kalibrierung oder bei den späteren Phasen entstehen. Die Läufe
limitieren den virtuellen Adressraum auf je 28 GiB, damit ein einzelner
Versuch auf dem gemeinsam genutzten Rechner abbrechen kann. Ein
fehlgeschlagener Lauf erhält den Exit-Status und seine bis dahin
gemessenen Werte.

## Dateneffizienz

Für feste unabhängige Testdaten und Qualität $Q$ vergleichen wir
$\eta_D=(Q_\mathrm{nachher}-Q_\mathrm{vorher})/D$ mit $D$ als Zahl
verarbeiteter Trainingstokens. Wiederholungen zählen zu $D$.
Gezielte Überprüfungen, Auswahl aus einem Kandidatenpool, verarbeitete
Ziele und ungefilterte Datensätze werden je nach Verfahren separat
ausgewiesen. So bleiben eingesparte Trainingsdaten und der zusätzliche
Aufwand für die Auswahl sichtbar. Bei vergleichbarem Datenbudget
berichten wir auch die absolute Qualität und die Lernkurve.

Für die Ressourceneffizienz zählen die gemessene Trainingszeit sowie
die tatsächlich gezählten oder klar als Schätzung ausgewiesenen
Operationen. Ein Vorwärtstick besucht jede Kante einmal. Lokale
Schreibereignisse und Auslese kosten zusätzliche Arbeit. Die CPU-Energie
des Testrechners ist ohne Leserechte am Energiezähler nicht verfügbar.
Wir berechnen daher keine Effizienz pro Joule aus nomineller Leistung.
