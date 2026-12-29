# Wie stark stört die zweite Aufgabe?

Entwicklungsversuch mit drei gepaarten Starts und zwei Lernwelten.
Der [Plan `late`](recovery-acquisition.md) verwendet hier 48 Durchgänge
für A und acht für B. Die direkten Regel- und Faktenfragen kommen je
129.024-mal vor, die entsprechenden Verweise je 18.432-mal. Der B-Zweig
hat jeweils ein Sechstel dieses Umfangs. Gemessen wird auf der Validierung.
F und R beziehen sich auf dieselben 16 Anordnungen bekannter Namen.
Die letzte Spalte zu jeder Aufgabe umfasst 56 Paare neuer Namen.

| Start | A vor B F / R / R neu | A nach B | B nach B | A nach erneutem A | B nach erneutem A |
|---|---|---|---|---|---|
| 18001 | 12 / 8 / 48 | 0 / 0 / 0 | 9 / 6 / 29 | 14 / 8 / 45 | 0 / 0 / 0 |
| 18002 | 11 / 12 / 46 | 0 / 0 / 0 | 7 / 1 / 8 | 13 / 11 / 39 | 0 / 0 / 0 |
| 18003 | 10 / 8 / 15 | 0 / 0 / 0 | 7 / 0 / 0 | 9 / 14 / 36 | 2 / 0 / 0 |

Beim letzten Start kommt auch in B keine vollständige Regelgruppe zustande.
Ein Ausfall von A allein ist kein ausreichender Beleg für erfolgreiche
Interferenz durch eine neu erworbene Regel.

## Erhalt zuvor richtiger Einzelantworten

| Start | Erhalten F | Erhalten R | Differenz in Prozentpunkten |
|---|---:|---:|---:|
| 18001 | 26,7 % | 59,7 % | +33,0 |
| 18002 | 44,9 % | 60,8 % | +15,9 |
| 18003 | 40,4 % | 53,9 % | +13,5 |

Die mittlere Differenz ist 20,8 Prozentpunkte, die Stichprobenstreuung
10,6 Punkte. Beide Gruppenquoten haben am Ende den Boden erreicht. Einzelne
Antworten können weiter gelingen, obwohl für keinen neuen Namenskontext
alle 16 Entscheidungen stimmen. Als Hauptvergleich eignet sich deshalb
der Erhalt auf gleichen einzelnen Fragen in Verbindung mit einer eigenen
Prüfung auf vollständigen Transfer.

## Kontrolle der Übungsabstände

`refresh` ersetzt in B jedes achte Paket von vier Batches durch das
entsprechende Paket von A. `refreshBlock` verwendet dieselben A- und
B-Batches in derselben Reihenfolge innerhalb der jeweiligen Aufgabe,
zieht die Wiederholungen jedoch innerhalb jeder Lernphase zu einem Block
zusammen. Die letzte Auffrischung und die zwölf folgenden B-Batches sind
in jeder Phase gleich. Die beiden Varianten kommen am Ende auf 36
beziehungsweise null vollständige neue Regelgruppen von A. Alle 36
stammen aus Start 18002. Das begründet die unabhängige Wiederholung.

Die weiteren Zweige setzen B mit der bisherigen Trainingshistorie fort
oder mischen genau die B-Batches mit festem Schlüssel. Das Archiv bewahrt
auch diese Verläufe und alle Messpunkte ohne Gruppenerfolg auf.

[Validierungsarchiv](recovery/life-b.json.gz) · [Lernpläne](tools/recovery/history.py)

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/recovery_study_check.py" docs/benchmarks/recovery/life-b.json.gz --deep
root=$(mktemp -d)
python3 -B "$tools/recovery_study.py" "$root/history" --jobs 3 \
  --passes 48 --style late --fixed-ports \
  --arms A AB otherMode mixB mixContinue refresh refreshBlock AB-A
~~~
