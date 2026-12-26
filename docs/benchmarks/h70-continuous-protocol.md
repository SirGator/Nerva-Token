# H70-J · Wann verschlechtert sich der Abruf im Tokenstrom?

[H70-I](h70-dynamics.md) aktivierte die lokale Dynamik erst bei der
Abfrage. Jetzt prüfen wir sie ab dem ersten Token. Wir übernehmen
die dort ausgewählten Stärken für Hemmung und Rezeptor (0,125 und
0,875). Modulation und Konkurrenz bleiben aus. Wir verwenden die
Schreibregel aus F, Erhalt 0,9995, offenes Lesen der Spur und dieselbe
zyklische Topologie mit 128 Neuronen, 2.048 Kanten und vier internen
Schritten. Wir wählen keine neuen Parameter aus.

## 1. Durchgehende Verarbeitung und isolierter Abruf

Das Präfix umfasst die vier Paare, die Ablenkungen, gegebenenfalls
die Ersetzung und den Schlussmarker. Für jede Abfrage verzweigen
wir vom identischen Zustand nach dem Marker. Jede Frage läuft vier
Schritte ohne weiteres Schreiben. Eine Antwort beeinflusst keine
andere Frage. Im durchgehenden Lauf bleiben die bisherigen Ausgaben,
die Spur und die Zustände der Übertragung bis in die Abfrage erhalten.

| Arm | Dynamik im Präfix | Start der Abfrage |
|---|---|---|
| Open | Aus | Aus Ruhe ohne Zusatzdynamik |
| Query | Aus | Aus Ruhe mit Zusatzdynamik |
| Prefix | An | Aus Ruhe ohne Zusatzdynamik |
| Both | An | Aus Ruhe mit frischer Zusatzdynamik |
| LiveOpen | Aus | Durchgehend ohne Zusatzdynamik |
| Live | An | Durchgehend mit Zusatzdynamik |
| LiveInstant | Momentane Gleichgewichtswerte | Durchgehend mit momentanen Werten |
| LiveReset | An | Nur Verlauf der Zusatzdynamik auf null setzen |
| LiveErased | An | Nur Spur löschen, Zellaktivität und Übertragungsverlauf behalten |

Die ersten beiden Arme entsprechen A und H aus I. Pro Arm und
Initialisierung trainieren wir einen eigenen gewichteten linearen
Lesekopf auf den 54 Trainingsbelegungen für die Längen 0, 16 und 64
wie in [H70-G](h70-read-protocol.md). Einzig LiveErased übernimmt
den Kopf von Live. Dieser direkte Eingriff prüft den Einfluss der Spur
bei unveränderter Kalibrierung. Die übrigen Vergleiche erfassen den
jeweils erreichbaren Abruf mit passend trainiertem Kopf.

Die zehn Initialisierungen 2001 bis 2010 sehen alle vier Füllfolgen
mit Seeds 2101, 2103, 2107 und 2109. Jeder Viererblock besteht aus
denselben vier Schlüsseln in variierender Reihenfolge. Die 15
Testbelegungen und 16 Reihenfolgen sind wie in I vom Kopftraining
getrennt. Geänderte Endbelegungen können mit dem Training überlappen.

Primäres Maß ist der Anteil [vollständiger Treffer aus E](h70-update-protocol.md)
unter allen 960 Fällen je Arm, Initialisierung, Füllfolge und Länge.
Alle zwölf Antworten vor und nach den beiden alternativen Änderungen
müssen stimmen. Wir mitteln über die vier Füllfolgen je Initialisierung.
Bei Länge null sind sie identisch. Wir entscheiden jede Frage getrennt
bei mindestens acht von zehn Initialisierungen.

1. **Durchgehender Nutzen** verlangt bei 64 mindestens fünf Prozentpunkte
   für Live über LiveOpen und höchstens fünf Punkte Rückstand bei 0 und 16.
2. **Präfixnutzen** verlangt bei 64 mindestens zwei Punkte für Prefix
   über Open und für Both über Query.
3. **Zeitlicher Verlauf** verlangt bei 64 mindestens zwei Punkte für
   Live über jeweils LiveReset und LiveInstant.
4. **Spurenbeitrag** verlangt bei 64 mindestens zehn Punkte für Live
   über LiveErased. Ein Vorteil belegt keine ausschließliche Speicherung
   in der Spur.

## 2. Zwischenmessungen vor der Ersetzung

Für jedes Präfix prüfen wir nach 0, 1, 2, 4, 8, 16, 24, 32, 48 und
64 Fülltokens die vier unveränderten Zuordnungen. Abfragen und Marker
laufen auf Kopien. Sie verändern den weiteren Verlauf nicht. Wir
vergleichen dieselben Präfixe ohne und mit Zusatzdynamik (Open und
Prefix) jeweils mit **demselben eingefrorenen Open-Kopf** der
betreffenden Initialisierung und offenem Abruf aus Ruhe. Der feste
Kopf erlaubt Vergleiche über die Zeit, kann aber auf eine veränderte
Darstellung empfindlich reagieren.

| Modus | Fülltokens | Schlussmarker |
|---|---|---|
| Full | Reguläre Verarbeitung | Reguläres Schreiben |
| Pause | Regulär weiterrechnen, nur Zerfall der Spur ohne neue Schreibbeiträge | Reguläres Schreiben |
| Restore | Wie Full, danach unmittelbar vor dem Marker nur die Spur durch die gealterte Ausgangsspur aus Pause ersetzen | Reguläres Schreiben |
| NoMarker | Wie Full | Nur ein Zerfallsschritt ohne Markerbeitrag |
| Decay | Nur Zerfall der Ausgangsspur | Nur ein weiterer Zerfallsschritt |

Weil alle Zwischenabfragen aus Ruhe beginnen, genügt bei NoMarker
und Decay die Spur nach dem zusätzlichen Zerfallsschritt. Die
Markeraktivität wird nicht benötigt. Full und Restore teilen vor dem
Eingriff exakt denselben Verlauf. Bei Pause kann das Ausbleiben neuer
Schreibbeiträge auch spätere Zellzustände verändern.

Wir zählen pro Zelle 240 Belegungen, vollständig richtige Vierergruppen,
einzeln richtige Antworten (von 960) und die Schnittmenge der bei
Länge null und bei der jeweiligen Länge vollständigen Gruppen. Für
Open/Full müssen die vollständigen Vierergruppen bei 0, 16 und 64
multipliziert mit vier exakt dem Zähler before_all aus Teil 1 entsprechen.

Für Open und Prefix prüfen wir separat bei 64 Fülltokens, ob Pause
und ob Restore jeweils mindestens zehn Prozentpunkte mehr vollständige
Vierergruppen als Full erreichen. Es gelten jeweils die Mittel über
vier Füllfolgen und die Schwelle von acht aus zehn Initialisierungen.
NoMarker und Decay sowie der zeitliche Verlauf dienen der Diagnose.
Schlechterer Abruf mit einem festgelegten Lesekopf beweist keine
irreversible Löschung der Information.
