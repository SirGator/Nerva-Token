# Welche Zeit braucht das Netz für Auswahl und Schreiben?

**Ein weiterer Takt nach der Ziffer lässt das Netz auf den Auftrag
reagieren. Für die richtige Schreibweise reicht das selten.** Bei
gleicher Gesamtzeit wie im [ursprünglichen Versuch](dialog-words-serial-selection.md)
steigt die Zahl richtig geschriebener erster Wörter von 5 auf 3.886,
wenn mehr Zeit für die Rückwirkung der eigenen Buchstaben zur
Verfügung steht. Bei den zweiten Wörtern gehen dabei 3.070 Treffer
verloren. Von 7.080 neuen Wortpaaren gelingen 67 in allen vier Varianten.

## Identische Übungen bei veränderter Zeiteinteilung

Jedes der 60 geübten und 60 zurückgehaltenen Dreierwörter enthält
drei verschiedene Buchstaben. Innerhalb jeder Menge prüfen wir jedes
ungeordnete Paar in beiden Reihenfolgen mit den beiden letzten
Ziffern. Für `ABC|DEF1` muss das Netz `ABC.` erzeugen, für
`ABC|DEF2` dagegen `DEF.`. Es gibt keine Auswahlmaske. Die Gewichte
sind bei der Auswertung eingefroren. Neuronen und synaptische Spuren
entwickeln sich ab dem ersten Reiz bis zum Ende der Antwort weiter.

| Plan | Takte je Übung | Erstes neues Wort / 14.160 | Zweites neues Wort / 14.160 | Neue Gruppen / 7.080 | Bekannte Gruppen / 7.080 |
|---|---:|---:|---:|---:|---:|
| `input`, bisher | 19 | 5 | 6.910 | 0 | 0 |
| `decide` | 20 | 10 | 5.995 | 0 | 0 |
| `short` | 13 | 10 | 2.940 | 0 | 0 |
| `longer` | 14 | 147 | 2.123 | 0 | 1 |
| `feedback` | 19 | 3.886 | 3.840 | 67 | 123 |
| `spaced` | 26 | 516 | 2.638 | 2 | 5 |

Kein Plan erreicht das [vorab festgelegte Ziel](dialog-words-serial-tempo-protocol.md)
von 3.540 neuen und 5.664 bekannten vollständigen Gruppen. Auch die
Teilschwelle verfehlen alle. `feedback` erreicht 1.633, 1.190, 584
und 479 statt mindestens dreimal 708 erster Wörter. Der geforderte
Erhalt von 6.910 zweiten Wörtern fehlt ebenfalls.

## Der Auftrag kommt an

Die [kürzeste Signallaufzeit](https://github.com/SirGator/NERVA_Math/blob/2cddac9/docs/late-selection.md)
beträgt bei diesen Graphen drei Takte. Für jede Reihenfolge tauschen
wir allein die Ziffer. Bei 12.000 der 14.160 Vergleiche sind zwei
verschiedene Anfangsbuchstaben gefragt.

| Plan | Erster Buchstabe wechselt / 14.160 | Beide verschiedenen Anfänge richtig / 12.000 | Beide Wörter mit Punkt in dieser Reihenfolge / 14.160 |
|---|---:|---:|---:|
| `input` | 0 | 0 | 0 |
| `decide` | 8.318 | 909 | 3 |
| `short` | 5.757 | 222 | 0 |
| `longer` | 8.504 | 1.154 | 14 |
| `feedback` | 10.235 | 2.527 | 1.128 |
| `spaced` | 8.794 | 1.953 | 71 |

Der primäre Vergleich `decide` gegen `input` verlängert allein die
Wartezeit nach der Ziffer um einen Takt. Der Wechsel der Ziffer
ändert nun häufig die Entscheidung. Sogar bei korrekten Anfängen
gehen viele vollständige Antworten verloren. Bei Auswahl des ersten
Wortes bestehen 12.067 der Antworten von `decide` aus dreimal
demselben Buchstaben und Punkt. Unter `feedback` sind es noch 422.

## Was die Rückwirkung erklärt

`short` und `feedback` verwenden identische Eingaben und dieselbe
Zeit bis zum ersten Buchstaben. Bei `feedback` bekommt jeder
ausgegebene Buchstabe vor der nächsten Entscheidung zwei Leertakte
zusätzlich. Dazu kommt der Takt mit dem Buchstaben selbst. Die Zahl
der vollständigen neuen Gruppen steigt im Trainingsverlauf auf 1,
18, 34 und 67. Dieselben zusätzlichen Takte mit langsamer Eingabe
helfen `spaced` nur wenig. In diesen Vergleichen sind zusätzliche
Zeit und die Möglichkeit, auf das letzte Zeichen zu reagieren,
gekoppelt. Ein [Eingriff bei festem Zeitverlauf](dialog-words-serial-feedback.md)
prüft den Beitrag des Zeichens.

Die vier Starts sind dieselben wie im Ausgangsversuch. Nach den
ersten beiden Zwischenständen von `feedback` haben wir einen
[Vergleich der Lernsignale](dialog-words-serial-roles-protocol.md)
festgelegt. Diese Auswahl ist explorativ.

## Kosten und Nachprüfung

Je Graph bleiben 4.720 Updates, 113.280 Übungen und 453.120 Zielzeichen
gleich. `feedback` und `input` benötigen jeweils 2.152.320 neuronale
Trainingstakte. Für die 20 zusätzlichen Läufe wurden 923,204 CPU-Sekunden
beim Training, 281,903 bei der Ausgabeprüfung und 0,261 beim Export
gemessen. Der größte Einzelprozess benötigte 47.860 KiB. Der bereits
archivierte Kontrollarm ist darin nicht enthalten.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_serial_tempo.py \
  docs/benchmarks/dialog-words/serial-tempo.json.gz
~~~

Die [Prüfung](tools/dialog_word_serial_tempo.py) rekonstruiert alle
Übungen, vergleicht Startwerte, Programme, Paketfolgen und Zeitpläne
mit der Kontrolle und liest alle vier Messpunkte pro Graph aus.
Für einen neuen Lauf mit eigenem Archiv wird zusätzlich
`--train tempo --binary target/release/examples/neural_dialog --jobs 2`
verwendet. Der Vergleich mit den archivierten Kontrollen prüft auch
die binäre Identität der Programme.
