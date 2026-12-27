# H96 · Entwicklung, Stabilisierung und Fine-Tuning mit Fast

H96 bindet den nativen Fast-Sprachverlust an den bestehenden
Phasenplan. Der Korpus, die 22 Zielpositionen pro Geschichte und die
Fast-Dynamik folgen H94. Die Phasen steuern die dauerhafte
Gewichtsanpassung und die Struktureingriffe an Batchgrenzen.
Die kontinuierliche Inferenz kann die lokalen Spuren auch bei
eingefrorenen Modellparametern verwenden.
[Korpus](h94-corpus.md) · [Kopfform und Kontextbefund](h95.md)

## Eingriffe und Kontrolle

In Entwicklung darf der strukturelle Arm einen erregenden
Relaisknoten mit zwei neuen Synapsen neben einem vorhandenen
Pfad bilden. Der Gradient bestimmt den Pfad. Die Erzeugung
behält den alten direkten Pfad bei. Der Startwert jeder
neuen Kante beträgt 0,02. Der Arm erlaubt höchstens 64 zusätzliche
Neuronen, beim Millionenlauf einen. Stabilisierung entfernt über
die bestehende Heuristik pro Batch bis zu zwei schwache Kanten
mit geringer geschätzter Bedeutung. Gebundene Eingabe- und
Ausgabeidentitäten bleiben erhalten. Die Heuristik verlangt
eine Stärke bis 0,07 und |Gewicht × Gradient| bis $10^{-4}$.
Fine-Tuning hält die Struktur fest.

Die globale Lernrate hat je Phase Faktoren 1, 0,5 und 0,2.
Die optionale dauerhafte Oja-Regel verwendet die Aktivitätswerte
und die bei Fast festgelegten weichen Gates. Ihre Rate 0,0005
halbiert sich in Stabilisierung und schaltet sich im Fine-Tuning ab.
Die kurzlebige Spur bleibt mit Schreibstärke 0,65 in jeder Phase
und bei der Auswertung aktiv. Jede unabhängige Geschichte startet
aus Ruhe.

| Arm | Phasen und Lernratenfaktoren | Dauerhafte Oja-Regel | Struktureingriffe |
|---|---|---|---|
| fixed | Ein globaler Faktor von 1 | Aus | Aus |
| scheduled | Drei Phasen | Aus | Aus |
| local | Drei Phasen | Entwicklung und Stabilisierung | Aus |
| plastic | Drei Phasen | Entwicklung und Stabilisierung | Geburt, später Pruning |

## Budgets

Alle Arme derselben Größe verwenden dieselben Trainingsgeschichten,
Seeds, Reihenfolgen und Validierungs- und Teststichproben.
Die Messung verwendet feste Obergrenzen an Evaluationsfenstern für
die zwei Übergänge. Die übergebene Qualität ist der negative
Validierungsverlust. Für diesen Vergleich sind die Schwellen für
vorzeitige Übergänge außerhalb des Spannenbudgets gesetzt.
Das Modell läuft auf der CPU. Die Größen enthalten den Ausgangswert
vor Geburt.

| Startneuronenzahl | Seeds | Arme | Updates und Batch | Ziele | Val/Test |
|---:|---|---|---|---:|---|
| 1.000 | 13501–13503 | alle vier | 1.024 × 4 | 90.112 | 64/64 |
| 10.000 | 13501 | scheduled, plastic | 256 × 4 | 22.528 | 24/24 |
| 999.999 | 13501 | plastic | 3 × 1 | 66 | 1/1 |

Bei den 1.000er-Läufen fallen die Übergänge nach 256 und 512 Updates,
bei 10.000 nach 64 und 128. Der Millionenlauf hat je Phase ein Update.
Das ist eine technische Probe für drei aufeinanderfolgende
Strukturpolitiken. Seine einzelne Testgeschichte dient der
Funktionsprüfung. Der Host adressiert jeden Lauf separat.
Wir messen tatsächliche Strukturänderungen, Laufzeit, Host-RAM,
Testverlust und den kontextabhängigen Verbtreffer bei richtigem
Präfix. Zusätzlich zählen wir Paare, bei denen beide Verbantworten
korrekt sind. Das Wortpaar mit Tierwechsel bildet die Gegenprobe.
