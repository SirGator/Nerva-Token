# Die Begrenzung ab der Feinabstimmung erhält die kurze Antwort

Beide Graphen erreichen die [vorab gewählten Schwellen](dialog-year-late-protocol.md)
für die vertraute Frage und die unmittelbar folgende Ausgabe.
Keiner erreicht 36 von 220 auf dem längeren Text. Beim positiven
Start steigt die Trefferzahl für die vertraute Frage von 13 auf
171, beim negativen bleibt sie mit 172 gegenüber 173 fast gleich.

## Vertraute und neue Rahmen

Wir begrenzen die gemeinsamen Parameter des langsamen Zustands
erst ab Update 2.641 mit `D = 0,02`. Die ersten acht protokollierten
Messpunkte bis 2.640 stimmen bis auf die Zeit mit den
[unbegrenzten Läufen](dialog-year-slow.md) überein. Verglichen
werden freie Antworten samt Endsignal für je 220 unbekannte Jahre.
`Früh` bezeichnet die [Begrenzung ab dem ersten Update](dialog-year-drift.md).

| Rahmen | Positiv ohne | Früh | Spät | Negativ ohne | Früh | Spät |
|---|---:|---:|---:|---:|---:|---:|
| `end` |116|139|208|213|215|211|
| `period` |146|55|199|207|216|204|
| `sentence` |17|23|192|173|215|182|
| `question` |13|0|171|173|214|172|
| `new` |11|0|33|53|7|57|
| `long` |12|0|3|16|0|21|

Am Ende des Trainings erreicht die nachträgliche Prüfung mit jeweils
richtigem Präfix diese Werte auf den 3.520 Trainingsfragen. Bei allen
880 gemeinsamen Fragen stimmt das Ergebnis aller fünf Entscheidungen
mit der freien Ausgabe überein.

| Start | Verlust der letzten 330 Updates | Verlust am Endstand | Zielpositionen / 17.600 | Alle fünf / 3.520 |
|---|---:|---:|---:|---:|
| [Positiv](dialog-year-copy/final/late-positive.json.gz) |0,04646|0,05628|17314|3246|
| [Negativ](dialog-year-copy/final/late-negative.json.gz) |0,03397|0,03437|17455|3376|

Die [frühere Verschlechterung am Ende](dialog-year-steps.md) bleibt
für diesen positiven Start wesentlich kleiner. Es handelt sich um
zwei Kopplungen auf demselben Graphen 16461. Die Schranke gilt für
einen isolierten Beitrag bei festem Stromverlauf. Sie garantiert
keine Stabilität der kompletten rekurrenten Dynamik. Ein Vorteil in
natürlichen Texten bleibt offen.

## Ressourcen und Prüfung

Je 48 Epochen, 5.280 Updates, 3.886.080 Übergänge, 844.800 Ziele,
zuletzt 800 Zellen und 29.770 Verbindungen. GPU-Speicher abgetastet
auf einer RTX 3060, RSS je Prozess.

| Start | Training s | Max. RSS KiB | GPU MiB | Freie Ausgabe s | CPU-Prüfung s | CPU RSS KiB |
|---|---:|---:|---:|---:|---:|---:|
| [Positiv](dialog-year-copy/late-positive-16461.json.gz) |365,52|319596|426|4,48|49,54|31508|
| [Negativ](dialog-year-copy/late-negative-16461.json.gz) |364,51|319112|394|4,46|50,04|31292|

~~~sh
d=docs/benchmarks/dialog-year-copy
for v in positive negative
do
  a="$d/late-$v-16461.json.gz"
  python3 -B docs/benchmarks/tools/dialog_year_copy.py "$a"
  python3 -B docs/benchmarks/tools/dialog_year_final.py "$a" "$d/final/late-$v.json.gz"
done
~~~
