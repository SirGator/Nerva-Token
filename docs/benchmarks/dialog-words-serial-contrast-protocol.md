# Welche Gegenüberstellung hilft bei getrennten Wiederholungen?

Beim [letzten zeitlichen Vergleich](dialog-words-serial-onset.md)
schlägt das richtige mittlere Zeichen in 1.440 von 1.440 Fällen die
vier unbeteiligten Buchstaben, sobald das erste Zeichen stimmt.
Es wird häufig vom wiederholten Buchstaben verdrängt. Bei Menschen
können sich [zeitliche Gruppierung und Wiederholung](https://pubmed.ncbi.nlm.nih.gov/9747528/)
gegenseitig beeinflussen. Im künstlichen Netz untersuchen wir, ob
das Training zwei mögliche Positionen der Wiederholung besser
auseinanderhalten kann. Die beobachtete Fehlerart AAA unterscheidet
sich von einem Auslassen der Wiederholung.

## Vor dem Training

Je 6.000 Updates, Startwerte 17035 bis 17040, mit Pausen zwischen
den Eingaben und vor der Antwort nach `strong-both`. Die Häufigkeit
jeder einzelnen Folge ist identisch zum vorigen Plan. Die neue
Gruppierung erlaubt den gezielten Vergleich bestimmter Antworten.

| Plan | Paar 1 | Paar 2 | Zusätzliche Vergleiche |
| --- | --- | --- | ---: |
| `plain` | keiner | keiner | 0 |
| `outer` | AAB und ABA | ABB und ABC | 9.600 |
| `back` | AAB und ABB | ABA und ABC | 9.600 |

Alle drei sehen die gleichen Vierergruppen in derselben Reihenfolge.
ABC steht für einen der beiden geübten Dreier mit diesem Anfang und
verschiedenen Zeichen. Die übrigen Vierergruppen sind in den ersten
zwei Antwortpositionen jeweils identisch. Nur das erste Paar der
dargestellten Gruppen liefert in der zweiten Antwortposition einen
zusätzlichen Gradienten aus der bereits vorhandenen Zuordnungsaufgabe.
Je Vergleich Gewicht 4, Temperatur 1, Gesamtgewicht 38.400 zusätzlich
zu 504.000 überwachten Tokens. Während der freien Ausgabe sind alle elf
Neuronen uneingeschränkt verfügbar. Kein Vergleichspartner und kein
erzwungenes Anfangszeichen gelangen in die Prüfung.

Wir prüfen beim letzten Stand, ob `outer` mindestens 36 von 180
zusätzlichen ABA-Folgen gegenüber **beiden** anderen Plänen richtig
ausgibt, bei jeweils mindestens vier von sechs Starts besser ist
und höchstens jeweils neun AAB oder ABB und drei vollständige
neue Dreiermengen verliert. Außerdem prüfen wir unverändert die
[gemeinsamen Schwellen](dialog-words-serial-onset-protocol.md#entscheidung)
für eine unabhängige Bestätigung. Der Plan ist ein Pilotversuch
mit bekannten Startwerten. Bessere geübte ABA-Folgen allein belegen
keine Übertragung auf neue Wortlängen.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_contrast.py comparison.json.gz \
  --binary target/release/examples/neural_dialog --train comparison --jobs 2
~~~
