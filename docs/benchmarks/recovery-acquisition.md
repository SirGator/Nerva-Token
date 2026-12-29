# Wann reicht die Trefferquote als Beleg für Transfer?

Im ersten Lernplan gelingen **75,5 % der Regelfragen mit neuen Namen**.
Von 168 Gruppen besteht jedoch keine alle Gegenproben. Wer nur den
ersten der beiden Hinweise benutzt, erreicht auf denselben Fällen 75 %.
Bei übereinstimmenden Hinweisen ist diese Strategie immer richtig. Bei
verschiedenen Hinweisen gelingt nur die Frage nach dem ersten Namen.

Die folgenden Messungen sind **Entwicklung**. Alle Entscheidungen über
Lernpläne beruhen auf den Starts 18001 bis 18003 und ihren Validierungen.
Die Testteile bleiben bei diesen Läufen geschlossen.

## Was als Gruppe zählt

Jede Zeile enthält einen Wert und einen Punkt als Abschluss. Der Graph
wählt beide Zeichen frei unter allen 23 Ports. Auch ein Punkt an der
ersten Stelle wird aufgezeichnet. Das Netz kennt keine Eingabe für die
jeweilige Welt.

| Beispiel bei geradem Start | Soll |
|---|---|
| `ABM\|CDN!AB` | Die im Lernen festgelegte Eigenschaft von AB. |
| `ABM\|CDN?AB` | `1.` in Welt 12 und `2.` in Welt 21. |
| `EF=CD\|ABM\|CDN?EF` | Der Verweis führt zu CD. Die Antwort wechselt gegenüber der zweiten Zeile. |
| `EF=CD\|ABM\|CDN!EF` | Dieselbe Eigenschaft wie bei direkter Abfrage von CD. |

Der [Generator](tools/recovery/tasks.py) vertauscht die beiden Fragemarker
`!` und `?` bei ungeraden Starts. Pro geordnetem Paar bilden vier
Kategorienbelegungen × zwei Bezugsnamen × zwei Welten eine Gruppe.
Nur 16 richtige Antworten einschließlich aller Punkte ergeben eine
vollständige Gruppe. Die Fakten sind in beiden Welten gleich. Je acht
Namen stehen für die Antworten `1.` und `2.`. Jeder Anfangs- und jeder
Endbuchstabe gehört genauso oft zum einen wie zum anderen Wert.
Die Zuordnung benutzt zwei zufällig besetzte perfekte Paarungen. Sie
ist damit strukturiert, insbesondere stimmen ein Name und seine Umkehrung
hier überein. Das begrenzt Aussagen über willkürliche Einzelinformationen.

Jeder Start hat 16 Namen in A, 16 andere in B und je acht weitere Namen
für neue Fälle in Validierung, Test und späterer Wiederübung. Namen und
ihre Umkehrungen bleiben zusammen. Von 240 geordneten Paaren bekannter
Namen gehen 192 ins Training, 16 in die Validierung und 32 in den Test.
Bei vollständig neuen Namen gibt es 56 geordnete Paare. Ein Fakt über
einen solchen Namen ist ohne Zusatzinformation unbestimmt.

## Erwerb und Lernfolge

Die Tabelle zeigt vollständige Gruppen am festen Ende. Der Nenner ist
48 bei bekannten und 168 bei neuen Namen. Die Klammer nennt die Quote
der Einzelantworten auf neue direkte Regelfragen. Die letzte Spalte zählt
indirekte Regelfragen auf vollständig neuen Namen. Alle Prüffragen haben
denselben Umfang pro Lernplan. Die Übungsbudgets unterscheiden sich.

| Plan | Updates je Welt | F | R | Verweis | R neu | Verweis neu |
|---|---:|---:|---:|---:|---:|---:|
| `contrast` | 6.144 | 43 | 0 | 0 | 0 (75,5 %) | 0 |
| `separate` | 6.144 | 43 | 6 | 11 | 0 (80,5 %) | 27 |
| `paced` | 6.144 | 43 | 37 | 21 | 136 (96,7 %) | 73 |
| `even` | 9.216 | 45 | 34 | 26 | 136 (96,8 %) | 96 |
| `twin` 32 | 8.192 | 27 | 7 | 4 | 41 (85,3 %) | 10 |
| `twin` 48 | 12.288 | 33 | 23 | 14 | 83 (92,5 %) | 45 |
| `late` 32 | 8.192 | 28 | 24 | 0 | 104 (95,6 %) | 0 |
| `paired` 48 | 12.288 | 27 | 0 | 1 | 0 (85,3 %) | 7 |

Von `twin` 32 zu `late` 32 ändern sich die vollständigen Regelgruppen
auf neuen Namen von 41 auf 38, von 0 auf 28 und von 0 auf 38. Der
spätere Beginn der Verweise geht mit Transfer bei allen drei Starts
einher. Zugleich scheitert unter `late` jede vollständige Verweisgruppe.
Der ergänzende Versuch `paired` beginnt wie `late` 32 mit acht
Durchgängen reiner Regelübung und führt die indirekten Fragen wie
`twin` 48 nach der Hälfte aller Durchgänge ein. Keine vollständige
direkte Regelgruppe gelingt am Ende.

Die [Lernpläne](tools/recovery/schedule.py) verwenden 24 Beispiele pro
Update. `contrast` mischt Fragetypen für dasselbe Namenspaar. `separate`
ordnet dieselben Beispiele in Batches mit mehreren Paaren, jeweils für
eine Frageform. `paced` beginnt ein Viertel lang nur mit Regelfragen.
Es übt 73.728 direkte Regeln, 49.152 Fakten und 24.576 Verweise auf Regeln.
`even` gleicht die Direktfragen an, je 92.160, dazu 36.864 Verweise auf
Regeln. Darin steckt zusätzliche Übung der Kategoriezuordnung.

`twin` und `late` gleichen auch die Verweise und die Häufigkeit jeder
Belegung je Paar aus. Bei `twin` 32 sind es je 73.728 Direktfragen und
24.576 Verweise pro Fähigkeit. `late` beginnt mit Verweisen im letzten
Viertel. Diese Pläne verschieben auch den Beginn des Trainings mit
gleichen Kategorien. Der Vergleich isoliert daher keine Einzelursache.
Ein früherer Teilversuch mit nur Welt 12 und den Starts 18001 und 18002
ergab mit `staged` 85/112, ohne Verweise mit `direct` 0/112 vollständige
neue Regelgruppen zu je acht Fällen. Diese beiden Läufe pro Plan gehen
wegen der fehlenden zweiten Welt getrennt in die Auswertung ein.

## Dieselben Fragen vor und nach weiterem Lernen

Für `twin` 32 dauert A 8.192 Updates. B lernt auf eigenen Namen und
X/Y mit 2.048 Updates. Die Häufigkeit direkter und indirekter Fragen
bleibt für F und R ausgeglichen. In beiden Welten gilt X → `1.`,
Y → `2.`. B enthält keine Kategorie und keinen Namen von A, verwendet
aber dieselben Buchstaben, Fragetypen und Antwortzeichen. Das Wiederlernen
wiederholt A von der ersten Übung an. Die Optimierer und der Lernplan
starten in jedem Teil neu. `otherMode` setzt B mit der vorhandenen
Feinabstimmung und den Momentenschätzungen fort.

| Start | A vor B F / R / R neu | Nach B | Nach B mit Historie | Nach Wiederlernen ab B ohne Historie |
|---|---|---|---|---|
| 18001 | 13 / 7 / 41 | 0 / 0 / 0 | 3 / 0 / 0 | 14 / 8 / 48 |
| 18002 | 8 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 18003 | 6 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 6 / 11 / 20 |

Die Spalten zählen vollständige Gruppen von 16 / 16 / 56 je Start.
Nur bei 18001 lässt sich das Verschwinden vollständiger Regelgruppen
beobachten. Bei 18003 treten 20 neue Erfolge erst nach der zweiten
Lernphase auf A auf. Eine Zählung nach Endstand allein würde sie
fälschlich als wiederhergestellt behandeln.

Bei **18001** ergeben dieselben IDs folgende Übergänge. Jede der vier
Zellen enthält erst die Zahl der Fälle und dann in Klammern die Zahl
der nach dem Wiederlernen richtigen Antworten aus genau dieser Teilmenge.

| Einheit | Erhalten | Verloren | Gewonnen | Zweimal falsch |
|---|---:|---:|---:|---:|
| F einzeln | 104 (104) | 141 (140) | 7 (4) | 4 (1) |
| R einzeln | 142 (137) | 96 (92) | 15 (10) | 3 (2) |
| R neu einzeln | 508 (502) | 357 (354) | 21 (17) | 10 (9) |
| R neu Gruppen | 0 (0) | 41 (38) | 0 (0) | 15 (10) |
| Verweis neu Gruppen | 0 (0) | 8 (0) | 0 (0) | 48 (0) |

38 der 41 verlorenen Übertragungen kehren nach Übung zurück. Zehn
weitere Gruppen gelingen erstmals. B erreicht nach der B-Phase 43/56
vollständige Regelgruppen auf neuen Namen und nach der erneuten
A-Phase 0/56. Die Verweise werfen eine eigene Frage auf. Trotz 298
zurückgekehrter von 311 verlorenen Einzelantworten bei neuen Verweisen
kehrt keine der acht verlorenen vollständigen Gruppen zurück.

Für eine erste Zeitmessung müssen 90 % der einzelnen Antworten an zwei
aufeinanderfolgenden Messpunkten gelingen. Gemessen wird ab null jeweils
nach 12.288 Beispielen. Das erste Ziel liegt für F bei 110.592 und beim
Wiederlernen bei 36.864 Beispielen. Für R auf neuen Namen liegt es beide
Male bei 110.592. Genau hier findet die erste Messung nach Einführung
gleicher Kategorien statt. Die Lernfolge begrenzt die Aussage über die
Geschwindigkeit des Abrufs. Aus dieser Beobachtung an einem Start lässt
sich weder ein allgemeiner Regelerhalt noch eine Zerstörung ableiten.

## Nachvollziehen

Die CPU-Läufe verwenden 78 Neuronen, 1.557 feste Kontakte mit lernbaren
Gewichten, je 78 individuelle Bias- und Gedächtniswerte und drei
gemeinsame Gate-Koeffizienten, insgesamt 1.716 trainierbare Skalare.
Der Graph erhält ein Zeichen je Takt und vor der Antwort zwei freie Takte.
A umfasst 196.608 Beispiele, 393.216 Zielzeichen und 2.850.816 Takte,
B jeweils ein Viertel davon. Bei sechs Graphen umfassen die vier
Lernzweige zusammen 1.465,79 CPU-s Training, 205,86 CPU-s Auswertung
und 1,24 CPU-s Export auf einem Ryzen 9 7900X. Der höchste gemeldete
Trainings-RSS der vier Zweige beträgt 92.396 KiB pro Prozess.

[Antworten der Lernfolge](recovery/life-a.json.gz) ·
[Erwerbsarchive](recovery/) · [Prüfung der Lernfolge](tools/recovery_study_check.py)

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery
python3 -B "$tools/recovery_pilot_report.py" "$p"/pilot-?.json.gz --replay "$p/pilot-replay.json.gz"
python3 -B "$tools/recovery_development.py" "$p/life-a.json.gz"
python3 -B "$tools/recovery_study_check.py" "$p/life-a.json.gz" --deep
python3 -B -m unittest discover -s "$tools" -p 'test_recovery*.py'
~~~

Die Archive enthalten Rohantworten in der Reihenfolge des Generators.
Für jede Messung sichern sie Prüfsummen von Fragen, Programm und Graph.
`--deep` erzeugt auch Trainingsdaten und Pläne neu. Die lokale
Trainingsdatei enthält Laufzeiten. Daher ist beim Vergleich unabhängiger
Wiederholungen die Prüfsumme des eingefrorenen Exports maßgeblich.
`--expand` schreibt eine Zeile je Fall. Zum erneuten Training genügen
der [Token-Stand mit Verzweigungen][token] und [NERVA][framework] für
das Programm sowie die Skripte dieses Berichts.

~~~sh
cargo build --offline --locked --release --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/recovery_study.py" "$root/history" --fixed-ports --jobs 3
python3 -B "$tools/recovery_study_check.py" "$root/history/study.json.gz" \
  --seed 18001 --arm AB --expand "$root/lost.jsonl" --experiment life-a --revision 8f06974
python3 -B "$tools/recovery_pilot.py" "$root/a"
python3 -B "$tools/recovery_pilot.py" "$root/b" --seeds 18001 18002 --worlds 12 --styles staged direct
python3 -B "$tools/recovery_pilot.py" "$root/c" --styles separate paced
python3 -B "$tools/recovery_pilot.py" "$root/d" --styles even --passes 48
python3 -B "$tools/recovery_pilot.py" "$root/e" --styles twin
python3 -B "$tools/recovery_pilot.py" "$root/f" --styles twin --passes 48
python3 -B "$tools/recovery_pilot.py" "$root/g" --styles late
python3 -B "$tools/recovery_pilot.py" "$root/h" --styles paired --passes 48
~~~

Die Archive a bis c entstanden mit der früheren Binärdatei auf dem
Stand `c6697cb`. Der erneute Lauf `pilot-replay` mit dem Programm
`ae583f6` auf Start 18001 in Welt 12 stimmt in allen vier Exporten und
5.120 Antworten mit a überein. Die Erwerbsläufe ab d und die Lernfolgen
nutzen das zweite Programm. Dieselben Graphen im Erwerb und in der
Lernfolge zählen jeweils als eine Initialisierung.

[token]: https://github.com/SirGator/Nerva-Token/tree/ae583f6
[framework]: https://github.com/SirGator/NERVA/tree/5f3adc71fa04ccbeb41382b559caef0af9703c8c
