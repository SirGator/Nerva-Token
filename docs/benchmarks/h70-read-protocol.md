# H70-G · Hilft aktivitätsabhängiges Lesen bei der Reaktivierung?

Vorabplan nach den [Kontrollen zu H70-F](h70-joint-controls-protocol.md).
Lesen während der Eingabe beeinflusst auch die nächsten Schreibvorgänge.
Darum untersuchen wir zusätzlich isolierte Abfragen auf derselben Spur.

## Modell und Auswahl

Wir fixieren die Schreibregel aus F (−0,5, 12, 9, 8), den Erhalt 0,9995
und den Graphen je Seed mit 128 Neuronen und vier Schritten pro Token.
Für jede Kante mit Spur s und Kanalvorzeichen p (+1 erregend, −1 hemmend,
0 für Gatter) verwenden wir vor jedem Schritt die auf [−1, 1] begrenzten
Ausgaben x der Quelle und y des Ziels. Mit t = s / 0,9 gilt

    r = sigmoid(c₀ + c₁ |x| + c₂ |y| + c₃ |t| + c₄ p x y t)
    Übertragungsfaktor = 1 + r s

Alle Kanten teilen die fünf Parameter. Die Regel erhält weder Tokenrollen
noch externe Entscheidungen. Bei abgeschaltetem Gatter gilt r = 1.
Die Abfrage startet für jeden Schlüssel aus Ruhe und liest vier Schritte
lang ohne Schreiben. Die Spur bleibt während der Abfrage konstant.

Wie in [F](h70-joint-protocol.md) verwenden wir 54 Trainingsbelegungen
und 12 Validierungsbelegungen, Änderungen innerhalb der jeweiligen
Teilmenge, vier Rotationen, dieselben Füllseeds und die Gewichtung
6, 3 und 1. Für jeden Kandidaten und jeden Graphen wird der lineare
Ridge-Kopf auf **0, 16 und 64** Fülltokens angepasst (JointLong).
Zielgröße ist die mittlere Validierungs-NLL aus F mit gleichem Gewicht
für die drei Antwortarten, alle drei Längen und die Graphen 881 und 883.

Die Suche verwendet die gleiche Leseregel durchgehend. Sie beginnt
mit fünf Nullen und friert nach jeder Stufe die gewählten Parameter ein.

1. Scalar prüft c₀ in der Reihenfolge 0, −1, 1, −3, 3, −6, 6.
2. TraceOnly prüft c₃ in der Reihenfolge 0, −6, 6, −12, 12, −24, 24.
3. Adaptive testet pro Runde von einem gemeinsamen Ausgangspunkt aus
   c₁, c₂ und c₄ einzeln, jeweils zuerst minus, dann plus. Die ersten
   Schrittweiten sind 16, 16 und 32. In den zwei weiteren Runden werden
   sie jeweils halbiert. Alle drei Parameter bleiben in jeder Runde wählbar.

Je Stufe bzw. Runde gewinnt die erste kleinste NLL bei strikter
Verbesserung gegenüber dem Ausgangspunkt. Wiederholungen dürfen aus
identischen Bewertungen übernommen werden. Die Suche vergleicht
verschachtelte Regeln und ermittelt kein globales Optimum.

## Testarme

| Arm | Eingabe bis einschließlich Schlussmarker | Abfrage aus Ruhe |
|---|---|---|
| OpenRead | offen | offen |
| Scalar | konstant | konstant |
| TraceOnly | nur Spurbetrag | nur Spurbetrag |
| Adaptive | vollständig | vollständig |
| QueryOnly | offen | vollständig |
| StaticQuery | offen | nur Spurbetrag |
| PrefixOnly | vollständig | offen |
| Erased | vollständig | Spur gelöscht |

Jeder Arm erhält seinen passend trainierten Kopf. Erased übernimmt den
Kopf von Adaptive. Die drei Eingriffe auf einzelne Phasen übernehmen die
oben ermittelten Gatterparameter unverändert. Damit messen wir den
Nutzen der jeweils verfügbaren Antwortmuster mit neu kalibriertem Kopf.
Die Phasenumschaltung ist ausschließlich ein diagnostischer Eingriff.

## Prüfplan

Gleiche 15 Ausgangsbelegungen, 16 zurückgehaltene Reihenfolgen und
[Zähler wie in E](h70-update-protocol.md). Pro Zelle zählen 960 Fälle.
Ein vollständiger Treffer verlangt alle vier richtigen Antworten vor
und nach jeder von zwei möglichen Änderungen desselben Schlüssels.
Auch hier überschneiden sich mögliche Endbelegungen mit dem Training.

* original und new übernehmen die je zehn Graphen und zwei Füllseeds aus
  F. OpenRead muss alle Zähler von JointLong exakt reproduzieren.
* fresh umfasst die Graphseeds 1103, 1109, 1117, 1123, 1129, 1151,
  1153, 1163, 1171 und 1181 mit den Füllseeds 941 und 947.
  Die Grammatik und Testbelegungen bleiben gleich.

Wir entscheiden jedes Kriterium separat pro Kohorte. Mindestens acht
von zehn Graphen müssen nach Mittelung über beide Füllfolgen alle
Bedingungen des jeweiligen Kriteriums erfüllen. Maß ist immer der Anteil
vollständiger Treffer. Bei Länge null sind die beiden Folgen identisch.

1. Bei 64 liegt Adaptive mindestens fünf Prozentpunkte über **jedem**
   der Arme OpenRead, Scalar und TraceOnly. Bei 0 und 16 liegt Adaptive
   jeweils höchstens fünf Punkte unter OpenRead oder darüber.
2. Bei 64 liegt QueryOnly jeweils mindestens fünf Punkte über StaticQuery
   und OpenRead. Das prüft den Abruf bei gleicher gespeicherter Spur.
3. Bei 64 liegt Adaptive mindestens fünf Punkte über PrefixOnly.
   Das prüft den zusätzlichen Nutzen beim Abruf nach adaptivem Präfix.

Die Kriterien betreffen die synthetische Änderungsaufgabe innerhalb
der trainierten Längen. Sie erlauben keine Aussage über Sprachqualität.
