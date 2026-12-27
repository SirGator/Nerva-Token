# Was entscheidet über das zweite Verb?

Die drei gate27-Graphen treffen bei vorgegebenem erstem Antwortsatz
**283 von 288** zweiten Verben. Ohne die Bildung synaptischer Spuren
bleiben **125 Treffer**. Dieser Unterschied besteht auch dann, wenn
der erste Antwortsatz immer richtig ist.

| Start | Treffer / 96 | Ohne Schreiben / 96 | Frühes Tier ohne Schreiben / 48 | Spätes Tier ohne Schreiben / 48 | Zwei Spenderantworten nach 13 Eingaben |
|---|---:|---:|---:|---:|---:|
| 14701 | 94 | 32 | 7 | 25 | 2 von 46 |
| 14702 | 96 | 48 | 11 | 37 | 1 von 48 |
| 14703 | 93 | 45 | 17 | 28 | 0 von 45 |

„Früh“ und „spät“ bezeichnen die Position des Tiers, dessen Geräusch
als zweites genannt werden soll. Bei voller Dynamik liegen die
entsprechenden Summen bei 141 und 142 von je 144, bei ausgeschalteten
Schreibvorgängen bei 35 und 90. Die zeitliche Asymmetrie ergänzt die
[Intervention im zweiten Satz](direct-binding-windows.md). Die früher
genannte Information kann gerade im weiteren Verlauf auf neue
Schreibvorgänge angewiesen sein.

## Der Tausch alleine überträgt die Zuordnung selten

Gepaarte Geschichten unterscheiden sich in einem einzigen Tierwort
und verlangen dasselbe erste Verb. Unmittelbar vor der Frage tauschen
wir nur die Zustände der kurzlebigen Kantenspuren aus. Von 139 Paaren,
bei denen zunächst beide Antworten richtig waren, folgen danach **drei**
beidseitig der jeweils anderen Geschichte. Kein Netz erreicht das
[vorab verlangte Verhältnis von zwei Dritteln](direct-binding-second-protocol.md).
Die Zahlen beziehen sich ausschließlich auf die Validierung und die
zweite Verbentscheidung bei vorgegebener Fortsetzung.

| Nach Eingabe | Veränderte Entscheidungen / 288 | Beide Spenderantworten / 139 |
|---|---:|---:|
| direkt nach dem unterschiedlichen Tierwort | 8 | 0 |
| 13, am Ende der Beschreibung | 87 | 3 |
| 16, unmittelbar vor dem ersten Verb | 103 | 6 |
| 17, nach dem ersten Verb | 108 | 3 |
| 19, nach dem ersten Antwortsatz | 53 | 0 |
| 21, nach dem zweiten Ortswort der Antwort | 10 | 0 |
| 22, direkt vor der Messung | 0 | 0 |

Am Ende der Beschreibung betreffen 80 von 87 Änderungen das früher
genannte Tier. Die Spur wirkt je nach Zustand des übrigen Netzes
unterschiedlich. Der Austausch kann eine bislang richtige Entscheidung
stören. Eine gestörte Entscheidung allein belegt keine Übertragung
des anderen Tierworts. Für den Kontrast der Ausgabeneuronen verwenden
wir dieselbe [Zerlegung](direct-binding-swap.md) wie beim ersten Verb.

## Daten und Prüfung

Elf eingefrorene Modelle benötigten zusammen 101,19 s bei maximal
42.696 KiB RSS je CPU-Prozess. Die Vorhersagen ohne Eingriff und ohne
Schreiben stimmen mit den früheren Trefferzahlen überein. Der letzte
Tausch lässt alle Logits unverändert.

[14701](direct-binding-second) · [14702](direct-binding-second/14702) ·
[14703](direct-binding-second/14703)

~~~bash
python3 -B docs/benchmarks/tools/direct_second.py --combined docs/benchmarks/direct-binding-second
~~~

Für einen neuen Lauf nimmt `--models` den Ordner der Graphen und
`--reference` den Ordner der ursprünglichen Auswertung desselben Starts an.
