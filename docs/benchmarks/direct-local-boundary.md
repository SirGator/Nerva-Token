# Was über die Satzgrenze wirken muss

Bei der Ausbildung reichen in dieser Aufgabe die fortlaufende
Zellaktivität und ihre lokale Vorgeschichte aus. **Die gleichen 20.480
Wortentscheidungen** entstehen auch dann, wenn wir die schnellen
Synapsenspuren nach jedem Trainingsschritt löschen. Alle Modelle
verwenden im Haupttest wieder dieselbe vollständige Netzwerkdynamik.

[Vorab festgelegter Versuch](direct-local-boundary-protocol.md) auf
20 neuen Grundgraphen mit zwei umgekehrten Zuordnungen. Eine Folge
verlangt die richtige Farbe und danach den Punkt. Pro Abstand 2.560
Aufgaben. Die letzte Spalte zählt Punkte schon an der ersten Stelle.

| Beim Lernen behalten | Gesamt / 10.240 | 0 Ticks | 1 | 2 | 4 | Früher Punkt |
|---|---:|---:|---:|---:|---:|---:|
| Alles | 9.945 | 2.371 | 2.519 | 2.560 | 2.495 | 38 |
| Aktivität und Detektorgeschichte | 9.945 | 2.371 | 2.519 | 2.560 | 2.495 | 38 |
| Nur schnelle Spuren | 8.314 | 1.386 | 2.130 | 2.410 | 2.388 | 1.278 |
| Nichts | 8.302 | 1.378 | 2.126 | 2.410 | 2.388 | 1.290 |
| Aktivität, Spuren auch im Satz gelöscht | 9.945 | 2.371 | 2.519 | 2.560 | 2.495 | 38 |

Alle drei Bedingungen für den Beitrag der Aktivität sind erfüllt.
Gegenüber dem Neustart gewinnen beide primären Varianten je 1.643
Folgen auf 17 von 20 Grundgraphen. Der gepaarte Unterschied beträgt
16,04 Prozentpunkte. Ein deskriptives 95-%-Perzentilintervall über
10.000 Ziehungen ganzer Grundgraphen mit Zurücklegen reicht von
11,39 bis 21,04 Punkten. Nur Spuren gewinnen zwölf Antworten auf
einem Graphen. Der Wechselwirkungskontrast
`(full − trace) − (activity − reset)` beträgt −12.

Die **Qualitätsgrenze verfehlt** das Modell diesmal ohne Pause
mit 92,62 %. Insgesamt sind es 97,12 %. Sieben der 20 Grundgraphen
lösen beide Zuordnungen vollständig. Nach dem [vorigen Lauf](direct-local-context.md)
mit über 95 % bei jedem Abstand ist das eine wichtige Einschränkung.

## Welche Verbindungen entstehen?

Über die 40 Modelle verteilt entstehen mit voller Vorgeschichte
2.479 erregende und 721 hemmende Kontakte. Nach Neustarts sind es
1.893 und 1.307. Besonders an den Ausgängen für die beiden Anweisungen
„gleich“ und „anders“ sinkt die Zahl hemmender Kontakte mit positivem
Gewicht von 839 auf 321. Die richtigen Ausgangswörter im Test sind
Farbe und Punkt. Die übrigen Ausgänge können mit ihnen konkurrieren
und zurückwirken.

Von 721 hemmenden Quellen-Ziel-Paaren bei voller Vorgeschichte bleiben
719 gleich, wenn wir die Spuren an jeder Grenze abräumen. Beim Neustart
bleiben nur 374 gleich. Das legt einen gekreuzten Test von Quellwahl
und späterer Gewichtsentwicklung nahe. Die Kontakthäufigkeit allein
erklärt die Leistung noch nicht.

Das Löschen schneller Spuren ausschließlich **im Betrieb** ändert bei
voller Ausbildung 26 einzelne Wörter und senkt die Trefferzahl von
9.945 auf 9.942. Die Aufgabe erfordert nur zwei Hinweise. Zudem bleibt
das Lernen langfristiger Gewichte und der Zellströme in jedem Arm aktiv.
Aus dem Versuch folgt keine allgemeine Aussage über die Notwendigkeit
schneller Spuren bei längeren Geschichten.

## Reproduktion und gespeichertes Modell

[Antworten, Kontakte und Prozessdaten](direct-local-boundary),
200 Prozesse mit 778,932 CPU-Sekunden und höchstens 20.320 KiB RSS
pro Prozess. Die zusätzliche Demonstration unten trainiert separat
denselben ersten Graphen. Der Dateiname muss frei sein.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_boundary.py
python3 -B docs/benchmarks/tools/direct_local_boundary.py --collect /tmp/new-boundary --jobs 6
ex=target/release/examples/neural_signal
"$ex" --local-pairing switch context boundary 16052 0 full save /tmp/full.nvt
printf 'weiß anders\nschwarz gleich\nweiß gleich\nschwarz anders\n' |
  "$ex" --stream-words /tmp/full.nvt signed 2 --gap 4
~~~

Bei 0, 1, 2 und 4 stillen Schritten erscheinen in diesem Beispiel
„schwarz.“, „schwarz.“, „weiß.“ und „weiß.“. Bei acht Schritten
erscheint viermal „schwarz.“. `--gap` fügt nur zwischen den
Eingabewörtern derselben Zeile freie Rechenschritte ein. Ohne Angabe
bleibt der alte Ablauf erhalten.
