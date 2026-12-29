# Die erste Stelle lernen und später zwischen beiden wählen

Im [vorab festgelegten Versuch](dialog-roles-protocol.md) lernen
alle fünf ausgewogen trainierten Graphen die erste Stelle für
sämtliche zwölf unbekannten Anordnungen. Nach dem Wechsel zur
späten Auswahl liefern sie bei **57 von 60** Anordnungen für `1`
und `2` dieselbe Antwort. Bei 119 von 120 Einzelentscheidungen
gewinnt einer der beiden Buchstaben. Der Fehler liegt fast immer
in der Wahl zwischen ihnen.

## Die drei vorgeschlagenen Beispiele

Für `AB → A`, `CD → C`, `EF → E` lernen alle fünf Netze alle drei
Zuordnungen. Auf `FA`, `BE` und `DC` gelingt keine der 15 Antworten.
Für jedes dieser Beispiele kam die Zielklasse nie als positives
Ziel vor. Nur `DC` ist die Umkehrung eines gesehenen Paars. Sobald
auch die umgekehrten Zuordnungen in den Trainingsdaten stehen,
gelingen alle 15 Antworten. Dann ist `DC` selbst trainiert. Für
die ausgewogene Verteilung gilt das Gleiche.

Nach dem zweiten Teil sind die folgenden Zahlen Treffer von fünf
Startgraphen, jeweils mit Zellaktualisierung und schneller Spur.

| Trainingspaare | AB1 → A | AB2 → B | FC1 → F | FC2 → C |
|---|---:|---:|---:|---:|
| drei, eine Richtung | 5 | 5 | 1 | 0 |
| drei, beide Richtungen | 5 | 5 | 2 | 5 |
| neun, beide Richtungen | 3 | 2 | 2 | 4 |

## Gemeinsame, vollständig zurückgehaltene Paare

`AF CF BC BE DE AD` sowie alle Umkehrungen fehlen in jedem Training.
Jede Spalte zählt über fünf Graphen. „Erste“ ist die Aufgabe ohne
Zahl nach 120 Updates, „erhalten“ dieselbe nach 480. „Beide“ verlangt
zwei korrekte Antworten auf dieselbe Anordnung bei Wechsel der Zahl.
„Alle vier“ verlangt das auch bei Umkehrung der Buchstaben. Keine
Einschränkung der acht Ausgabeneuronen auf die zwei Kandidaten.

| Verteilung und Mechanismen | Erste /60 | erhalten /60 | mit Zahl bekannt | neu /120 | beide /60 | alle vier /30 |
|---|---:|---:|---:|---:|---:|---:|
| drei, eine Richtung, beide Mechanismen | 30 | 34 | 30/30 | 42 | 10 | 0 |
| drei, beide Richtungen, beide Mechanismen | 60 | 58 | 60/60 | 71 | 15 | 3 |
| neun, beide Mechanismen | 60 | 60 | 123/180 | 62 | 2 | 0 |
| neun, ohne beide | 60 | 59 | 151/180 | 68 | 8 | 1 |
| neun, nur Zell-Gate | 60 | 60 | 122/180 | 62 | 2 | 0 |
| neun, nur schnelle Spur | 60 | 59 | 151/180 | 68 | 8 | 1 |
| neun, beide und plastische Struktur mit Oja | 60 | 60 | 118/180 | 65 | 6 | 0 |

Die beiden Mechanismen sind das zustandsabhängige Zell-Update und
die aktivitätsabhängige synaptische Schreibregel. Normale
Rekurrenz und trainierbare Synapsen, Bias und Zeitkonstanten bleiben
in jeder Bedingung aktiv. Im primären Lauf erreichen 5/5 Graphen das
erste Kriterium und 0/5 das zweite. Nur 5 von 45 **bekannten** Paaren
gelingen in allen vier Varianten. Dieselbe Reizfolge mit wiederholtem
Zeichen wie `CC2` gelingt in 60 von 60 Fällen. Die drei bekannten
Paare erhalten im kleineren Training mit beiden Richtungen dreimal
so viele Wiederholungen pro Fall wie die neun im größeren.

## Was ändert sich durch den Auswahlreiz?

Wir summieren pro Paar die vier Logitdifferenzen „Ziel minus anderer
Buchstabe“. Die Unterschiede zwischen den Zahlen allein und zwischen
den Reihenfolgen allein heben sich aus dieser Summe `J` heraus.
Laut [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/65e06d3/Token/Stability/AssignmentSquare.lean)
ist `J > 0` für vier strikte Siege notwendig. Im primären Lauf steigt
der Mittelwert von −0,066 nach 120 auf 0,202 nach 240 und 0,525 nach
480 Updates. 29/30 Summen sind am Ende positiv. In keinem Fall sind
alle vier einzelnen Differenzen positiv. Auch bei einer Beschränkung
auf die zwei Buchstaben scheitert die vollständige Auswahl.
Die Auswertung benutzt die vom Modell bereits temperaturgeregelten
Logits. Dezimalstellen nahe null hängen von der Rechengenauigkeit ab.

| Eingriff vor dem Auswahlsignal, primärer Lauf | erste /60 | zweite /60 | Antwort unverändert bei Wechsel /60 | außerhalb des Paars /120 |
|---|---:|---:|---:|---:|
| keiner | 32 | 30 | 57 | 1 |
| Spur löschen | 32 | 30 | 57 | 1 |
| keine Schreibvorgänge ab Start | 32 | 30 | 57 | 1 |
| Zellzustand samt Detektoren löschen | 10 | 10 | 48 | 80 |
| beide löschen | 10 | 10 | 48 | 80 |
| sechs Schritte Pause | 5 | 29 | 55 | 51 |
| 24 Schritte Pause | 10 | 10 | 60 | 80 |

Beim Löschen beider Zustände sind alle acht Logits für dasselbe
Auswahlsignal über alle 36 Vorgeschichten identisch. Bei gelöschten
Zellen und erhaltener Spur können kleine Logitunterschiede bleiben.
Es gibt hier keinen belastbaren Verhaltensvorteil der Spur. Diese
Aussage gilt für die untersuchte Einstellung und Zeitachse.

## Aufwand und Nachprüfung

Pro Graph 480 Updates, 5.760 Zielentscheidungen, 15.840 Übergänge.
48 Zellen und 400 Synapsen am Start. In der plastischen Bedingung
je vier neue Zellen mit acht Relaiskanten, 63–64 weitere neue
Synapsen und zwölf entfernte. Die 35 CPU-Prozesse samt Prüfungen und
Export benötigten zusammen 13,32 CPU-Sekunden bei bis zu 36.904 KiB
RSS je Prozess. Die 105 eingefrorenen Exporte (30.180–34.279 Byte)
wurden separat mit `raw` geladen. Alle 11.340 frei generierten
Antworten trafen ein Maximum der jeweiligen Messung
(0,57 CPU-Sekunden, bis 38.824 KiB). Gleichstände zählen in der
Erfolgsmetrik immer als Fehler. Die 30.240 kompletten
Logitvektoren, Verläufe und Prüfsummen stehen im [Archiv](dialog-roles/trial.json.gz).

~~~sh
python3 -B docs/benchmarks/tools/dialog_roles.py docs/benchmarks/dialog-roles/trial.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_roles.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

[Anschlussversuch zur Anordnung der Lerngruppen](dialog-roles-order-protocol.md)
