# Wann wechselt der Einfluss von den Eingabezellen zu den inneren Zellen?

In **246 von 521** anfangs korrekt beantworteten Vierergruppen
folgen vor dem zweiten Namen alle Entscheidungen der Herkunft der
Eingabezellen. Nach dem Fragezeichen folgen bei genau diesen Gruppen
alle Entscheidungen der Herkunft der inneren Zellen. Diese Zuordnung
gilt jeweils auch, wenn die drei übrigen Zustandsgruppen unabhängig
aus einer der beiden Vorgeschichten stammen.

## Was bedeutet „folgen“?

Wir halten die Frage fest und vertauschen in der Definition die beiden
letzten Silben. Danach stellen wir dieselben beiden Geschichten auch
der Frage nach dem anderen Namen gegenüber. Bei `Kofemi` und `Komife`
müssen Zahl und `?` daher in **entgegengesetzte Richtungen** wechseln.
Der [Einzelzellversuch](dialog-words-decision-cells.md) beschreibt die
Wortmenge und den Vergleich im Detail.

Wir mischen an fünf Zeitpunkten je vier Zustandsgruppen in allen
16 Kombinationen zwischen beiden Geschichten. Die vier Bits der
Maske kennzeichnen Eingabezellen (1), innere Zellen (2), Ausgabezellen
(4) und den übrigen Zustand einschließlich synaptischer Spuren (8).
Von der jeweiligen Schnittstelle an erhält jede Fortsetzung denselben
Rest der Frage und die beiden stillen Takte. Für jede Fragerichtung
gehört die Maske 0 zur passenden und die Maske 15 zur unpassenden
Definition.

* **Genügt** bedeutet, dass der wechselseitige Tausch allein dieser
  Gruppe alle vier richtigen ersten Ausgaben passend umkehrt. Für
  die inneren Zellen testen wir beispielsweise die Masken 2 und 13.
* **Bestimmt** bedeutet, dass in beiden Fragen alle 16 Mischungen der
  Herkunft dieser einen Gruppe folgen. Auch der Rücktausch muss also
  in jeder Zusammensetzung der übrigen Gruppen die Antwort bestimmen.
  Jede unpassende dritte Ausgabe verletzt diese Bedingung.
* **Ausnahmen beim Hinzufügen** zählen Fälle, in denen eine Gruppe von
  Zuständen zum Tausch genügt, eine echte Obermenge davon jedoch versagt.

| Schnitt im Beispiel | Eingabe genügt | Innere genügen | Eingabe bestimmt | Innere bestimmen | Ausnahmen beim Hinzufügen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vor `Ko` | 265 | 0 | 260 | 0 | 6 |
| Nach `Ko` | 263 | 0 | 260 | 0 | 6 |
| Nach `fe` | 263 | 0 | 261 | 0 | 4 |
| Nach `mi` | 0 | 216 | 0 | 181 | 37 |
| Nach `?` | 0 | 318 | 0 | 294 | 25 |

Das sind dieselben 521 Gruppen an jedem Schnitt. Die Ausgabezellen
allein und der übrige Zustand allein genügen in keinem Fall.
An den ersten drei Schnitten brauchen jeweils zwei Gruppen den
übrigen Zustand für jeden erfolgreichen Tausch, an den letzten
beiden Schnitten jeweils drei. Das ist keine isolierte Messung der
Synapsen. Spuren können bereits vor dem Schnitt auf die Zellen
gewirkt haben und anschließend mit den neuen Zellzuständen
weiterwirken.

## Zwei wiederkehrende Verläufe

In 148 Gruppen folgen alle Mischungen bis einschließlich der
vorletzten Silbe den Eingabezellen und danach sofort den inneren
Zellen. Bei weiteren 96 fehlt diese Eindeutigkeit direkt nach der
letzten Silbe und tritt nach dem Fragezeichen ein. Die 246 im
Eingangssatz verlangen nur die beiden äußeren Schnittpunkte.
In 211 Gruppen bestimmt an keinem der fünf Schnitte eine einzelne
Zustandsgruppe alle Entscheidungen.

| Zeitmuster der Definition | Ursprünglich richtig / 960 | Erst Eingabe, zuletzt innere Zellen genügen | Beide bestimmen jeweils alle Mischungen |
| --- | ---: | ---: | ---: |
| Ohne Pause | 251 | 121 | 117 |
| Pause vor den Endsilben | 0 | 0 | 0 |
| Dazwischen | 100 | 75 | 73 |
| Danach | 170 | 58 | 56 |

Die 3 840 Vierergruppen stammen aus 20 eingefrorenen Netzen der
[späten Übungsfolge](dialog-words-suffix-check.md). Wiederholte Uhren,
Wortpaare und Fragen desselben Graphen sind abhängig. Nimmt man
die 3 319 Gruppen hinzu, die bereits ohne Eingriff scheitern, erfüllen
nur 246 von 3 840 die strenge Kombination beider Endpunkte. Der
Versuch zeigt eine zeitabhängige kausale Wirkung im Modell. Die
Mischzustände können außerhalb natürlicher Verläufe liegen und
erlauben keine Aussage über die allgemeine Sprachqualität.

## Nachvollziehen

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_decision_path.py dialog-words/decision-path.json.gz
~~~

Die [Prüfung](tools/dialog_word_decision_path.py) verwendet auch
`suffix-check`, `rhythm` und `decision-cells`. Sie gleicht alle
61 440 gemeinsamen Messungen der zwei äußeren Schnitte exakt ab.
Dazu gehören die Logits für Zahl und Fragezeichen, das stärkste
andere Logit und dessen Portnummer. Die Endpunkte aller fünf Schnitte
müssen außerdem Gewinner und Logitdifferenz aus der
[Zeitmessung](dialog-words-rhythm.md) reproduzieren. Zur Wiederholung
mit einem neuen Archiv im selben Ordner dienen `--root PFAD_ZU_SUFFIX_CHECK`
und `--binary PFAD_ZU_NEURAL_DIALOG` mit derselben Messversion.
Die **614 400** Fortsetzungen brauchten zusammen 152,05 CPU-Sekunden
bei 153,54 s summierter Prozesslaufzeit und einem maximalen RSS
von 127 548 KiB.
