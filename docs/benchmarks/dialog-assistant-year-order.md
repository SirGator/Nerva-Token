# Die Anwesenheit der Ziffer wirkt viel stärker als ihre Position

Beim Hauptgraphen ändern **524 von 525 Vertauschungen den Gewinner
an der geprüften Stelle nicht**. Dagegen stärkt die Ersetzung
zweier gleicher Ziffern durch zwei andere die zugehörige Präferenz
in 503 Fällen in der erwarteten Richtung. Das Netz unterscheidet
viele Inhalte, nutzt deren Reihenfolge in dieser Prüfung aber kaum.

## Vorab festgelegte neun Vergleiche

In jedem Satz ersetzen wir die beiden ersten Ziffern der Jahreszahl
durch `11`, `22`, `12` und `21`. Die übrigen Ziffern, alle anderen
Eingaben, ihre Dauer und die ersten Ausgabebedingungen sind identisch.
Es handelt sich um künstliche Reize in den [neun bekannten
Entwicklungssätzen](dialog-assistant-year-change.md). Die Frage
verlangt die Zahl in der Reihenfolge des vorgelegten Satzes.
Das [Ziel](dialog-assistant-year-order-protocol.md) von sechs
beidseitig richtigen Entscheidungen bei `12` und `21` wird verfehlt.

| Graph | Beide bei `11` und `22` / 9 | Gewinner gleich bei `12` und `21` | Beide vor ihrem Tauschpartner | Beide ganz vorn | Median F | Median S | Median F − S |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`all`](dialog-assistant/year-order-all-17034.json.gz) | 2 | 9 | 0 | 0 | 6,1927 | 6,1880 | 0,0012 |
| [`fixed`](dialog-assistant/year-order-fixed-17034.json.gz) | 0 | 9 | 0 | 0 | 4,9824 | 4,8487 | −0,0049 |
| [`oja`](dialog-assistant/year-order-oja-17034.json.gz) | 2 | 9 | 0 | 0 | 6,9660 | 6,9251 | −0,0014 |
| [`structure`](dialog-assistant/year-order-structure-17034.json.gz) | 0 | 9 | 0 | 0 | 6,5153 | 6,5202 | 0,0030 |

`F` und `S` sind die gemittelten Effekte der früheren und der
späteren Ziffer auf den Vorsprung von A über B. `F − S` wird vor
dem Median je Vergleich ermittelt. Es ist genau der Unterschied
zwischen `AB` und `BA`. Die Summe misst den Unterschied zwischen
`AA` und `BB`. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/1561a29/docs/ordered-pair.md)
zeigt, warum ein großer Summeneffekt für die Auswahl der richtigen
Reihenfolge keine Untergrenze liefert. Selbst eine gemeinsame
Verschiebung der beiden Ausgabewerte kann eine fehlende
Unterscheidung der Reihenfolge nicht beheben.

## Alle drei Nachbarpositionen

Für die weiteren Stellen geben wir den identischen richtigen
Antwortanfang vor. Je Graph gibt es 35 Satzrahmen, drei Stellenpaare
und fünf Ziffernpaare. Jede der folgenden Spalten bezieht sich
auf die gleichen 525 Vergleiche. Die neun obigen sind enthalten.

| Graph | Richtig gerichteter Effekt `AA/BB` | Beide Gewinner `AA/BB` | Gewinner bleibt gleich `AB/BA` | Beide vor Tauschpartner `AB/BA` | Beide Gewinner `AB/BA` |
|---|---:|---:|---:|---:|---:|
| `all` | 503 | 23 | 524 | 0 | 0 |
| `fixed` | 502 | 1 | 520 | 2 | 0 |
| `oja` | 497 | 7 | 519 | 0 | 0 |
| `structure` | 506 | 12 | 522 | 4 | 0 |

Die Proben messen die nächste Ausgabe, keine vollständigen Antworten.
Ein gleichbleibender Gewinner schließt Unterschiede in den übrigen
neuronalen und synaptischen Zuständen nicht aus. Im
[nächsten Versuch](dialog-words-serial-digits-protocol.md)
prüfen wir den Erwerb der Reihenfolge ohne die zusätzlichen
Anforderungen der deutschen Textfragen.

Die 8.400 Entscheidungen auf der GPU benötigten zusammen 141,74
Sekunden Laufzeit und 141,37 CPU-Sekunden. Höchster Prozessspeicher
308.136 KiB. Der Speicher auf der GPU wurde für diese Diagnose nicht
separat erfasst. [Auswertung](tools/dialog_assistant_year_order.py)
und [Tests](tools/test_dialog_assistant_year_order.py) prüfen auch
die Orientierung der vier Differenzen.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_year_order.py" "$d/dialog-assistant" --data "$GERMANQUAD"
~~~
