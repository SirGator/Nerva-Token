# Wann wirken die synaptischen Schreibvorgänge?

Der [Spurentausch](direct-binding-swap.md) zeigte wenig Übertragung
unmittelbar vor der Frage. Als Nächstes unterbrechen wir zeitweise
ausschließlich die Bildung neuer Spuren. Aktivität, Zeit, bisherige
Spuren, das Lesen und die Erkennung lokaler Freisetzungen laufen weiter.
Das ist ein kontrollierter Eingriff in eingefrorene Modelle. Die normale
Generierung und das Training behalten ihre lokale Schreibregel.

## Vier Zeitfenster

Wir verwenden alle 16 Kombinationen aus zugelassenen und unterbrochenen
Schreibvorgängen. Die Buchstaben bezeichnen vier aufeinanderfolgende
Abschnitte der kurzen Szenen.

| Bit | Abschnitt | Eingaben ab Index 0 |
|---:|---|---|
| 1 | A, erster Ort einschließlich Startsymbol | 0 bis 6 |
| 2 | B, zweiter Ort | 7 bis 12 |
| 4 | F, erste Frage „Vom … her“ | 13 bis 15 |
| 8 | G, Rückführung der selbst erzeugten Wörter | ab 16 |

Die Zeit eines Schreibvorgangs kann später liegen als der Reiz,
der ihn verursacht hat. Aus dem Abschnitt folgt daher keine Zuordnung
zu einem bestimmten Tier oder Wort.

Wir nehmen die sieben eingefrorenen [Ortsmodelle](direct-binding-blocks.md)
mit Start 14701. Zur Wiederholung beschränken wir uns auf die ohnehin
trainierten Modelle mixed und gate27 mit Start 14702 und 14703.
Alle Läufe verwenden dieselben 96 kurzen Validierungsbeispiele.
Testkombinationen bleiben für die eigenständige Qualitätsmessung reserviert.

## Kontrollen und Zielgrößen

Alle 96 Fortsetzungen müssen bei Maske 15 mit dem unveränderten Modell
und bei Maske 0 mit der durchgehend ausgeschalteten Schreibstärke
wortgenau übereinstimmen. Maske 8 darf die erste Verbentscheidung und
die zugehörigen Logits bei identischer Vorgeschichte nie ändern.
Wir vergleichen auch bei einzelnen Abschnitten CPU und CUDA.

Primäre Größe ist die Zahl vollständig richtiger Fragepaare von 48
bei freier Fortsetzung einschließlich Endsymbol. Wir zählen auch das
erste Verb getrennt danach, ob der zuerst oder der zuletzt beschriebene
Ort gefragt ist. Zusätzlich messen wir den Logitabstand zwischen dem
richtigen ersten Verb und dem Verb des anderen Tiers.

Für jedes Fenster vergleichen wir alle mit allen außer diesem
Fenster, das einzelne Fenster mit der Nullbedingung und den mittleren
Zuwachs über alle 24 möglichen Reihenfolgen, in denen wir Fenster zur
Nullbedingung hinzufügen. Die Summe der vier mittleren Zuwächse muss
die Gesamtdifferenz ergeben. Negative Beiträge bleiben erhalten.
Die Reihenfolge der Wörter in der Geschichte ändert sich dabei nie.

Eine beständige Abhängigkeit von einem Zeitfenster sprechen wir
für gate27 nur dann aus, wenn sein Wegfall in jedem der drei Starts
mindestens zwölf vollständig richtige Paare kostet. Für eine
hinreichende Teilmenge verlangen wir höchstens zwei verlorene Paare
gegenüber allen Fenstern und mindestens 34 richtige Paare in jedem
Start. Alle Ergebnisse gelten für die hier getestete Satzform,
die eingefrorenen Parameter und diese Schreibregel.
