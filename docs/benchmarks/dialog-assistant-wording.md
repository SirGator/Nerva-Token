# Eine vertauschte Satzfolge kostet mehr als ein anderes Wort

Die beiden eingefrorenen Netze lösen in der vertrauten Satzfolge
jeweils 95 von 96 einfachen Python-Ausdrücken. Der Wechsel eines
einzigen Eingabeneurons lässt 94 und 95 richtige Antworten übrig.
Nach dem Vertauschen der beiden Sätze sind es nur noch drei und
fünf. **Wortwahl und einfache Ausdrücke überschreiten in beiden
Netzen die vorab gesetzte Differenz von 20 Treffern.** Für
zusammengesetzte Namen bleibt die Zuordnung offen. Schon die
Ausgangswerte von acht und sieben lassen dort wenig Raum für
einen weiteren Einbruch.

| Netz | Aufgabe /96 | Gewohnt | Ein Port | Umgestellt | Beides | Alle vier /96 | Alle 16 /24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | Wort | 74 | 71 | 19 | 18 | 11 | 0 |
| `oja` | Wort | 74 | 75 | 18 | 15 | 9 | 0 |
| `all` | Ausdruck | 95 | 94 | 3 | 2 | 2 | 0 |
| `oja` | Ausdruck | 95 | 95 | 5 | 6 | 5 | 0 |
| `all` | Zusammengesetzter Name | 8 | 6 | 0 | 0 | 0 | 0 |
| `oja` | Zusammengesetzter Name | 7 | 9 | 1 | 1 | 0 | 0 |

Beim Wort wandert die Positionsangabe vom Anfang ans Ende. Beim
Code wandert die Bitte um einen Python-Ausdruck vom Ende an den
Anfang. Die Bedeutung der Rechnung und die Variable bleiben
unverändert. Für beide Richtungen prüfen wir die genaue Zahl und
Häufigkeit der direkt erregten Neuronen. Alle betroffenen
Eingabeports kamen im Training vor.

Der Versuch belegt die Empfindlichkeit gegenüber der konkreten
Abfolge der Reize. Er trennt grammatische Rollen, den zeitlichen
Abstand eines Reizes zur Entscheidung und die Wirkung des letzten
Satzteils noch nicht. Auch die neuen Wörter sind hier sehr gezielt
gewählt. Ein Effekt bei beliebigen Synonymen folgt daraus nicht.

## Kontrolle und Aufwand

Jeder Bereich verwendet dieselben 96 Inhalte wie in der
[Umformulierungsprüfung](dialog-assistant-format.md), diesmal
jeweils mit **einheitlicher** Ausgangsform. Das erklärt abweichende
Ausgangswerte. 168 identische Fragen pro Netz ergeben dieselben
freien Antworten wie zuvor. Auch die 66 Anfragen des allgemeinen
Kontrollsatzes bleiben unverändert. Eine vollständige Gruppe
erfordert neben den vier Formulierungen alle vier Variationen des
Inhalts oder der Wahl. Der [Versuchsplan](dialog-assistant-wording-protocol.md)
lag vor dem ersten Lauf vor.

Je Graph 1.152 Antworten plus 66 Kontrollen auf der gemeinsam
genutzten GPU. [`all`](dialog-assistant/wording-all-17034.json.gz)
benötigte 7,179 s, 6,873 CPU-Sekunden und maximal 307.464 KiB
Prozessspeicher. [`oja`](dialog-assistant/wording-oja-17034.json.gz)
benötigte 5,618 s, 5,398 CPU-Sekunden und maximal 307.964 KiB.
Grafikspeicher wurde in diesem Test nicht separat gemessen.

~~~sh
d=docs/benchmarks
for arm in all oja
do
  python3 -B "$d/tools/dialog_assistant_wording.py" \
    "$d/dialog-assistant/wording-$arm-17034.json.gz" \
    "$d/dialog-assistant/$arm-17034.json.gz" --data "$GERMANQUAD"
done
~~~

[Auswertung](tools/dialog_assistant_wording.py) · [Tests](tools/test_dialog_assistant_wording.py)
