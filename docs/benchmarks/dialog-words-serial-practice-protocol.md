# Wie verlässlich wird das Schreiben nach längerem Üben?

Nach dem [Pilotversuch mit sechs Startwerten](dialog-words-serial-duration.md)
ist die gleichzeitige Beherrschung aller drei Wiederholungsformen
noch offen. Für die nächste Messung verwenden wir zwanzig neue
Startwerte von 17061 bis 17080 und 36.000 Updates pro Graph.
Es wird kein Modell nach dem Ergebnis ausgewählt.

Primär steht der gemeinsame Vergleich bis zur zweiten Antwortstelle
im Mittelpunkt. Er zeigte bei 18.000 Updates 140 von 180 ABA-Folgen
und 55 vollständige neue Dreiermengen. Der getrennte Vergleich
erreichte einen ABA-Treffer mehr bei zwei neuen Mengen weniger.
Die Kontrolle verwendet dieselben Pakete ohne Zusatzvergleich.

Wir halten die je 1.500 Updates für Entwicklung und Stabilisierung
fest. Danach wird nur die letzte Phase fortgesetzt. Die ausführbare
Datei, Reizabstände, 24 Kernzellen, Verbindungen und lokalen Regeln
bleiben wie im Pilotversuch. Nach jeweils 1.500 Updates prüfen wir
alle Ausgaben. Die Wiederholungsformen AAB, ABA und ABB sind geübt,
AAA und Vierer bleiben eigene Diagnosen.

## Maßstab vor dem ersten Lauf

* Am Ende mindestens 480 von 600 vollständig richtige Antworten
  **je** Wiederholungsform, 684 von 720 Einer und Zweier,
  1.140 von 1.200 geübte Dreier ohne Wiederholung und
  140 von 200 vollständige neue Dreiermengen. Jede Menge erfordert
  alle sechs Reihenfolgen mit Endzeichen.
* Für Verlässlichkeit muss der Plan zusätzlich bei mindestens 14 der
  20 Starts jeweils 24 von 30 Antworten je Wiederholungsform und
  sieben von zehn neuen Mengen zugleich erreichen.
* Weiterhin zeigen wir, wie viele der letzten drei Messpunkte diese
  Ziele erfüllen und wie viele einzelne Netze sie durchgehend erfüllen.
  Die Hauptentscheidung fällt bei Update 36.000.
* Getrennt prüfen wir den Vorteil des Lernsignals. Wir verlangen
  am Ende 60 zusätzliche ABA-Treffer und bei mindestens 14 Starts
  einen Gewinn. Höchstens zehn vollständige neue Mengen dürfen
  gegenüber der Kontrolle verloren gehen.

Ein erfolgreicher Langlauf bedeutet in dieser Frage nur, dass die
gezielte Exposition mit kurzem Alphabet funktioniert. Mehr Übung
verbraucht zusätzliche Datenkontakte und Zeit. Sprachliche
Umformulierungen benötigen eine eigene Prüfung.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_practice.py practice.json.gz \
   --binary target/release/examples/neural_dialog --train practice --jobs 2
~~~

Bei einer Unterbrechung erlaubt `--resume-grid` die Wiederverwendung
vollständig gespeicherter Läufe mit identischen Prüfwerten für
Programm und Exporte.
