# Welche Entscheidung trägt der Zustand nach der Frage?

Im [ersten gemeinsamen Netz](dialog-assistant-choice.md) entscheidet
die Anweisung bei 40 von 48 Wortpaaren die Verschiebung der Präferenz
in die richtige Richtung. Nur 19 Paare schlagen in beiden Richtungen
den jeweils anderen Kandidaten. Bei 18 Paaren gewinnt der geforderte
Kandidat in beiden Fällen gegen alle 641 Konkurrenten. Die JSON-Aufgabe
zeigt den umgekehrten Engpass. In allen 48 Paaren ist die erste Klammer
richtig, nur in drei Paaren stimmen beide vollständigen Antworten.

## Vergleich am ersten Unterschied

Zwei Aufgaben teilen die Fakten und wechseln die Anweisung. Wir messen
die erste Stelle, an der die beiden richtigen Antworten auseinanderlaufen,
einschließlich Stopp. Bis dahin erhalten beide Messungen nur das
gemeinsame richtige Antwortpräfix. Das Präfix ist in 106 der 384 Paare
der vertrauten Fassung nicht leer. So lässt sich zum Beispiel die
Operatorwahl nach einem langen Variablennamen prüfen, auch wenn der
Name selbst in freier Ausgabe vorher misslingt.

Für die beiden geforderten Neuronen `a` und `b` seien `x` und `y`
die jeweiligen Logitvorsprünge gegenüber der anderen Möglichkeit.
`x + y > 0` bedeutet eine Verschiebung in die passende Richtung.
Für zwei Siege im direkten Vergleich braucht es außerdem
`x + y > |x − y|`. Das folgt aus dem
[Vergleich zweier Ausgaben](https://github.com/SirGator/NERVA_Math/blob/main/Token/Stability/ContextPair.lean).
Wir zählen eine positive Verschiebung bzw. einen Vorsprung erst
oberhalb von 0,00001. Die tatsächliche Auswahl über alle Ports
folgt der implementierten Rangfolge. Bei jedem frei erreichten
Präfix muss der beobachtete Sieger exakt zur gespeicherten
Generierung passen.

| Neue Kombination, bekannte Frageform | Verschiebung positiv | Zweimal vor Alternative | Zweimal Rang 1 | Beide frei am Präfix | Beide frei richtig bis zur Stelle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wort | 40 | 19 | 18 | 48 | 18 |
| Änderung | 28 | 6 | 5 | 48 | 5 |
| Beleg | 25 | 2 | 2 | 48 | 2 |
| Vergleich | 27 | 9 | 9 | 48 | 9 |
| Python lesen | 37 | 16 | 13 | 45 | 13 |
| JSON | 48 | 48 | 48 | 48 | 48 |
| Ausdruck | 48 | 48 | 48 | 46 | 46 |
| Zusammengesetzter Name | 48 | 48 | 39 | 2 | 2 |

Je 48 Paare, `all`, Epoche 24. Bei zusammengesetzten Namen
wird die richtige Operation in beiden Richtungen in 39 Paaren
gewählt, sobald der gemeinsame Anfang vorliegt. In freier Ausgabe
kommen nur zwei Paare so weit. Bei der umformulierten Frage erreichen
gar keine der 48 Namensgruppen und nur eine der 48 Ausdrucksgruppen
beide Präfixe. Das präzisiert, wo sich ein zusätzlicher Lernversuch
lohnen könnte. Mehr Gewicht auf die Operation allein hilft wenig,
wenn das Netz vorher bereits den Namen verfehlt.

## Eingriff zwischen Frage und Antwortsignal

Wir trennen die Zellaktivität von den temporären Synapsenspuren im
[vorhandenen Ablauf](../../examples/neural_dialog/probe.rs).
Alle Messungen laufen mit eingefrorenen Gewichten, 1.296 Paaren pro
Netz und vier Bedingungen. Die Tabelle bezieht sich auf die 384
Paare der vertrauten Fassung mit neuen Inhalten. Die letzte Spalte
zählt neu erfolgreiche Paare gegenüber dem intakten Zustand.

| Training | Gelöscht | Zweimal Rang 1 | Verloren | Gewonnen |
| --- | --- | ---: | ---: | ---: |
| `all` | nichts | 182 | 0 | 0 |
| `all` | nur Spuren | 180 | 3 | 1 |
| `all` | Zellen und Auslösedetektoren | 1 | 181 | 0 |
| `all` | alles | 0 | 182 | 0 |
| `fixed` | nichts | 181 | 0 | 0 |
| `fixed` | nur Spuren | 179 | 4 | 2 |
| `fixed` | Zellen und Auslösedetektoren | 0 | 181 | 0 |
| `fixed` | alles | 0 | 181 | 0 |
| `oja` | nichts | 202 | 0 | 0 |
| `oja` | nur Spuren | 203 | 2 | 3 |
| `oja` | Zellen und Auslösedetektoren | 0 | 202 | 0 |
| `oja` | alles | 0 | 202 | 0 |
| `structure` | nichts | 190 | 0 | 0 |
| `structure` | nur Spuren | 191 | 2 | 3 |
| `structure` | Zellen und Auslösedetektoren | 0 | 190 | 0 |
| `structure` | alles | 0 | 190 | 0 |

Nach dem vollständigen Löschen sind die verglichenen Logits in
beiden Richtungen identisch. Die Auswertung bricht ab, falls ein
Unterschied verbleibt. Das Löschen nach der Frage kann eine Wirkung
während des Lesens übersehen. Der [Folgeversuch](dialog-assistant-traces.md)
schaltet deshalb schon ab dem ersten Zeichen das Schreiben ab.
Ein Startwert, nachträgliche Diagnose. Die erzwungenen Präfixe
zählen nie zum Ergebnis der freien Generierung.

## Nachrechnen

~~~sh
d=docs/benchmarks
for a in all fixed oja structure
do
  python3 -B "$d/tools/dialog_assistant_signal.py" \
    "$d/dialog-assistant/signal-$a-17034.json.gz" \
    "$d/dialog-assistant/$a-17034.json.gz" --data "$GERMANQUAD"
done
~~~

Die vier Messungen auf der gemeinsamen RTX 3060 dauerten zusammen
58,56 s für `all` und 89,89 s für `fixed`. Damit verbunden waren
54,42 und 44,70 CPU-Sekunden sowie maximal 308.268 und 306.864 KiB
Prozessspeicher. Für [`oja`](dialog-assistant/signal-oja-17034.json.gz)
waren es 52,33 s, 48,30 CPU-Sekunden und 307.604 KiB, für
[`structure`](dialog-assistant/signal-structure-17034.json.gz)
60,56 s, 59,65 CPU-Sekunden und 308.220 KiB. Die GPU lief zeitgleich mit anderen Versuchen.

[Messung all](dialog-assistant/signal-all-17034.json.gz) · [Messung fixed](dialog-assistant/signal-fixed-17034.json.gz) · [Training fixed](dialog-assistant/fixed-17034.json.gz) · [Kontrolltests](tools/test_dialog_assistant_signal.py)
