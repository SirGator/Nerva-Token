# Reicht eine längere Übungsphase für Wiederholungen?

Die [ABA-Lernkurven](dialog-words-serial-separate.md) steigen am
bisherigen Ende noch an. Auf denselben sechs Pilotstarts vergleichen
wir die drei Pläne ohne Zusatzterm, mit gemeinsamem und mit getrenntem
Lernsignal bis zur zweiten Stelle. Jedes Netz wiederholt zwölfmal
dieselben 1.500 Updates. Nur der letzte Abschnitt des dreiphasigen
Trainings wird verlängert. Entwicklung und Stabilisierung enden
weiterhin nach 1.500 und 3.000 Updates. Nach den ersten vier
Durchgängen müssen die Exporte und Antworten mit den früheren
Ergebnissen übereinstimmen.

Primär prüfen wir nach 18.000 Updates, ob ein Plan die
[gemeinsamen Qualitätsgrenzen](dialog-words-serial-onset-protocol.md#entscheidung)
erreicht. Für jeden Plan berichten wir die Veränderung seit
Update 6.000, alle zwölf ABA-Werte sowie die Anzahl der letzten
drei Messpunkte, an denen sämtliche Grenzen zugleich erfüllt sind.
Wir wählen keinen Zwischenstand aus. Eine unabhängige Bestätigung
erfordert neue Startwerte.

Als Vergleich für den Trainingsaufwand dienen identische
Beispielzahlen und 4.104.000 neuronale Takte je Lauf. Die sechs
Buchstaben kommen überall in derselben Häufigkeit vor. Keine
ungeübte Dreiermenge wird ins Training übernommen. Vierer und
dreifache Wiederholungen bleiben eigene Transferaufgaben.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_duration.py long.json.gz \
  --binary target/release/examples/neural_dialog --train long --jobs 2
~~~
