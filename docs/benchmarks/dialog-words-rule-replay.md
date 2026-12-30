# Reproduziert das heutige Trainingsprogramm die frühere Korrekturstudie?

**Ja.** Die 20 früheren Startwerte der [ersten Serie](dialog-words-rule-axis-check.md)
wurden jeweils mit und ohne zusätzlichen Verbvergleich neu trainiert.
Das aktuelle Programm legt die Vergleichsreihenfolge explizit fest.
Bei allen 40 Läufen stimmen die Übungsdaten, Aufteilung der Epochen,
Tokenzuordnungen, Lernkurven ohne Zeitangaben und die Prüfsummen
aller **160** eingefrorenen Modelle mit der früheren Ausführung
überein. Das gilt auch für die erzeugten Tokenfolgen der Einzelaufgaben
und fortlaufenden Gespräche. Der veränderte Programmstand erklärt den
Unterschied zur [zweiten Serie](dialog-words-rule-partners.md)
damit in diesen beiden Bedingungen nicht.

## Wie stabil ist der Vorteil?

Eine Korrekturgruppe erfordert alle 48 zugehörigen freien Verläufe.
Die Tabelle vergleicht dieselben Anfangsbedingungen mit und ohne
Vergleich zwischen „Gib“ und „Lass“. Eine positive Differenz ist
ein Vorteil des zusätzlichen Vergleichs.

| Serie | Ohne | Mit | Gewinn, Gleichstand, Verlust je Start | Differenz in Prozentpunkten | 95-%-Bereich |
| --- | ---: | ---: | --- | ---: | ---: |
| 16988 bis 17007 | 684/1.440 | 1.214/1.440 | 14, 5, 1 | +36,81 | +18,33 bis +56,18 |
| 17008 bis 17027 | 762/1.440 | 883/1.440 | 4, 14, 2 | +8,40 | −3,89 bis +22,57 |
| Zusammen | 1.446/2.880 | 2.097/2.880 | 18, 19, 3 | +22,60 | +10,62 bis +35,10 |

Auch bei den durchgehenden Achtergruppen ist der über beide Serien
gepoolte Wert mit Vergleich höher, 4.708/5.760 gegenüber 3.589/5.760.
Die Differenz beträgt 19,43 Prozentpunkte, Bereich +5,61 bis +33,12.
Bei Einzelfragen beträgt der Vorteil 469/480 gegenüber 439/480,
Bereich −2,50 bis +15,62 Prozentpunkte.

Die Intervalle sind eine nachträgliche Beschreibung der Streuung.
Für jede Zeile ziehen wir 20.000 Mal so viele gepaarte Starts mit
Zurücklegen, wie die jeweilige Serie enthält. Je Ziehung bleiben die
72 Gruppen eines Starts und beide Trainingsbedingungen zusammen.
Die Grenzen sind die mittleren 95 % der geordneten Differenzen.
Die Wiederholung mit denselben Startwerten zählt dabei kein zweites
Mal als zusätzliche Beobachtung. Die vorab festgelegte zweite
Prüfung bleibt verfehlt. Bei der Mehrheit der 40 Starts ergibt sich
ein Gleichstand oder ein Verlust. Für eine einzelne neue Initialisierung
sind die Mittelwerte folglich nur eingeschränkt aussagekräftig.

## Aufwand und Prüfung

Die Wiederholung benötigte 4.011,786 CPU-Sekunden im Training,
20,042 für Einzelprüfungen, 0,969 für Exporte und 765,527 für
fortlaufende Gespräche. Höchster beobachteter Prozess-RSS 99.624 KiB.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_rule_replay.py \
  docs/benchmarks/dialog-words/rule-replay.json.gz
~~~

[Messungen](dialog-words/rule-replay.json.gz) · [Prüfung und Auswertung](tools/dialog_word_rule_replay.py) · [Kontrolltests](tools/test_dialog_word_rule_replay.py)
