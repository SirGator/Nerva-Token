# Wann wirkt die erste erzeugte Antwort auf die zweite Entscheidung?

**Bei 2.224 Vergleichen bleibt in den ersten beiden Takten jeder
Ausgangswert identisch. Im dritten Takt ändert sich bei allen
Vergleichen mindestens ein Ausgang.** In den vier untersuchten
[deutschen Dialoggraphen](dialog-assistant-joint.md) fällt die nächste
Entscheidung bereits nach zwei Takten.

Ein Beispiel sind die ersten Wörter zweier möglicher Antworten.
Wir halten den gesamten Zustand unmittelbar vor der ersten Ausgabe
fest. Dann spielen wir einmal den richtigen ersten Reiz und aus
demselben Zustand einmal den alternativen ersten Reiz ein. Beide
dauern zwei Takte. Danach folgen zwei Leertakte. Die Wahl der zwei
Reize gehört allein zur Diagnose. Bei den eigentlichen Tests erzeugt
das Netz seine Antworten frei.

## Sensitivität und tatsächliche Auswahl

In den 768 Fragen mit neuer Inhaltskombination betrachten wir genau
die 556, bei denen der Wechsel des Auftrags den ersten Zielport ändert.
Je 96 stammen aus der Wortwahl, der Namensänderung, der Belegfrage,
dem Größenvergleich und der JSON-Ausgabe. Weitere 76 fragen nach einer
Python-Ausgabe. Die zwei Aufgaben zum Schreiben von Python-Ausdrücken
haben bei beiden verlangten Operationen einen gemeinsamen Anfang.

| Graph | Erstes Token richtig /556 | Anderer Gewinner in Takt 3 /556 | In Takt 4 /556 | Median der größten Logitänderung in Takt 3 |
|---|---:|---:|---:|---:|
| all | 352 | 12 | 67 | 1,045 |
| fixed | 366 | 42 | 89 | 1,168 |
| oja | 370 | 41 | 82 | 1,093 |
| structure | 354 | 20 | 89 | 1,055 |

Der Reiz hat im dritten Takt bereits eine breite Wirkung.
Im Graphen `all` ändern sich 321.932 von 356.952 einzelnen Werten
der 642 Ausgabeneuronen. Wie stark die Entscheidung von der Rückgabe
abhängt, ist damit noch offen. Ein Wechsel kann auch eine zuvor
richtige Entscheidung verschlechtern.

Die auf der CPU wiederholten ersten Entscheidungen stimmen in allen
Fällen mit der freien GPU-Ausgabe überein. In 2.178 Fällen hatte
das Modell einen der beiden untersuchten Reize tatsächlich gewählt.
Dort ist jeweils auch die zweite Ausgabe in Takt zwei identisch.
Beim Summieren entstehen keine unabhängigen Versuche über die
Graphen hinweg. Es sind jeweils dieselben Fragen.

Die Beobachtung stimmt mit der [lokalen Signallaufzeit](https://github.com/SirGator/NERVA_Math/blob/2cddac9/docs/answer-delay.md)
überein. Für wachsende Graphen setzt der Beweis eine passende
Verschaltung voraus. Wir stützen uns hier auf die gemessenen
Verzweigungen an den eingefrorenen Endständen. Das zweite Token
kann durchaus schon durch die Eingabe vorbereitet sein.
Der [nächste Trainingsvergleich](dialog-assistant-timing-protocol.md)
prüft, ob ein zusätzlicher Takt zwischen Ausgaben tatsächlich hilft.

## Nachvollziehen

Die [Messwerte](dialog-assistant/feedback-17034.json.gz) stammen
aus dem bestehenden [CPU-Vergleich](../neural-dialog.md#rückwirkung-eines-ausgegebenen-tokens-messen).
Die vier Messprozesse benötigten zusammen 185,103 Sekunden Laufzeit,
58,319 CPU-Sekunden und maximal 58.616 KiB RSS.

~~~sh
d=docs/benchmarks
python3 -B "$d/tools/dialog_assistant_feedback.py" \
    "$d/dialog-assistant/feedback-17034.json.gz"
~~~
