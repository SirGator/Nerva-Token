# Die gewachsenen Verbindungen passen zu den Zeitkonstanten

Im steilen Profil mit vier Schritten und gestreuten Zellwerten
gelingen **9.401 von 20.480 Fortsetzungen** in zwei getrennten
Wortströmen. Wenn nur die Faktoren innerhalb jeder Polarität neu
verteilt werden, bleiben im Mittel 603,5. Alle 20 Grundgraphen
verlieren. Das zeigt, wie stark die Ausbildung von der konkreten
Zuordnung abhängt. Dieselbe Umverteilung verändert zugleich alle
inneren Rückkopplungen. Der Beitrag der Verbindungen zu den
Ausgangszellen allein ist damit nicht isoliert.

## Gleicher Mittelwert in jeder Polarität

In jeder zufälligen Dreiergruppe erregender bzw. hemmender Zellen
koppeln wir die vorige Aktivität vor tanh mit 0,90, 0 und 0 zurück.
Die Referenz nutzt dreimal 0,30. Übrige Zellen, Ein- und Ausgänge
behalten 0,30. Der Test prüft die Mittelwerte und die Zuordnung
der Faktoren im ausgeführten Graphen. Alle Graphen trainieren lokal
mit mix2, ohne Kennzeichen für langsame oder schnelle Quellen.
Das [Protokoll](direct-local-timescales-protocol.md) folgt der
[Messung der beiden Wortwirkungen](direct-local-contrast.md).

| Schritte und Profil | Streuung | Start Tier / 320 | Start Paar / 320 | Strom Tier / 10.240 | Strom Paar / 10.240 |
|---|---|---:|---:|---:|---:|
| 3 steil | keine | 0 | 298 | 9.743 | 9.627 |
| 3 steil | E | 110 | 159 | 1.906 | 7.177 |
| 3 steil | I | 0 | 250 | 8.390 | 8.982 |
| 3 steil | beide | 114 | 166 | 1.542 | 6.188 |
| 4 steil | keine | 229 | 0 | 7.657 | 0 |
| 4 steil | E | 112 | 177 | 3.599 | 7.808 |
| 4 steil | I | 153 | 0 | 5.631 | 0 |
| 4 steil | beide | 101 | 203 | 2.444 | 6.957 |
| 3 gleichmäßig | keine | 143 | 267 | 7.643 | 10.162 |
| 3 gleichmäßig | E | 0 | 0 | 201 | 443 |
| 3 gleichmäßig | I | 75 | 285 | 4.069 | 9.552 |
| 3 gleichmäßig | beide | 0 | 0 | 370 | 415 |
| 4 gleichmäßig | keine | 99 | 22 | 3.062 | 197 |
| 4 gleichmäßig | E | 0 | 0 | 0 | 0 |
| 4 gleichmäßig | I | 70 | 8 | 2.146 | 720 |
| 4 gleichmäßig | beide | 0 | 0 | 4 | 4 |

Im Hauptvergleich mit vier Schritten steigt die Mindestquote um
23,87 Prozentpunkte. Auf 19 Grundgraphen verbessert sich der Mittelwert.
Die freie Generierung ab Tier verliert aber 40,00 Prozentpunkte
ab Ruhe und 50,91 im Strom. Das verfehlt das primäre Kriterium.
Nur die Streuung in erregenden Zellen bringt hier den Transfer auf
ungeübte Paare zurück. Keine Einstellung erreicht 95 % in allen
Aufgaben.

## Eingriffe am Hauptprofil

| Eingriff | Ganze Sätze / 20.480 |
|---|---:|
| Unverändert | 9.401 |
| Neue Faktorenverteilung, Mittel über vier | 603,5 |
| Gleichzeitige Zufallsquellen mit gleicher Polarität | 1.156 |
| Neue E gesperrt | 0 |
| Neue I gesperrt | 7.603 |
| I-Quellen vertauscht, Mittel über vier | 7.519,25 |
| Ohne Schreiben schneller Spuren im Betrieb | 9.418 |

Alle drei vorab festgelegten Quell- und Verteilungskontrollen verlieren
im Mittel auf jedem Grundgraphen. Die Schreibkontrolle gibt keinen
positiven Hinweis auf einen Beitrag der schnellen Spuren.

## Wiederholung

[Messungen](direct-local-timescales), 640 Prozesse auf den Graphen
16292 bis 16311 mit je zwei Zuordnungen. 2.477,078 CPU-s, höchstens
24.020 KiB RSS je Prozess.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_timescales.py
python3 -B docs/benchmarks/tools/direct_local_timescales.py --collect /tmp/new-timescales --jobs 7
~~~
