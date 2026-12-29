# Welche Fähigkeit verlangt ein ausgeschriebenes Verb?

Bei [zwei Namen in kurzen deutschen Sätzen](dialog-words-german.md)
kann die Zuordnung schon richtig sein und ein weiterer Buchstabe die
Antwort verfälschen. Wir ändern deshalb in getrennten Trainingsläufen
die Länge der Antwort. Alle 36 Eingabe- und 36 Ausgabeports bleiben
in jeder Bedingung verfügbar. Das Netz kennt nur die geforderte Länge.
Die Frage bleibt gleich, etwa `Kolu ist ein Hund. Lira ist ein Wolf. Kolu `.

**Ein Buchstabe allein** gelingt beim ersten Zeitschema für 355 von
396 neuen Gruppen. Mit Punkt sind es 227, mit ganzem Verb 185. Die
Unterschiede betreffen auch die anfängliche Wahl von `b` oder `h`.
Bei zwei Takten und den ausgeschriebenen Verben der Referenz ist
jede richtige Anfangsentscheidung zugleich eine richtige Fortsetzung.

## Drei Entwicklungsstarts

Alle 30 neuen Graphen erhalten je 117.504 Folgen in 4.896 Updates.
Eine Gruppe verlangt acht korrekte Antworten für dieselben neuen
Namen. Die Spalte „Erster Buchstabe“ verlangt nur die jeweils acht
Anfangsentscheidungen am Ende des Trainings. Die beiden letzten
Spalten betreffen jeweils 36 der 396 vollständigen Gruppen.

| Ziel und Bedingung | Takte je Zeichen | Erster Buchstabe / 396 | Vollständig / 396 | Treffer / 3168 | Gleicher Anfang | Gleiches Ende |
|---|---:|---:|---:|---:|---:|---:|
| `b` oder `h` |1|355|355|3120|21|27|
| `b` oder `h` |2|343|343|3096|16|31|
| `b.` oder `h.` |1|233|227|2865|17|14|
| `b.` oder `h.` |2|135|135|2785|12|4|
| `bellt.` oder `heult.`, Referenz |1|214|185|2811|22|2|
| Ganze Verben, Referenz |2|259|259|2974|1|23|
| Häufigere Übung ähnlicher Namen |1|195|178|2787|19|4|
| Häufigere Übung ähnlicher Namen |2|212|212|2920|2|17|
| Schreiben deaktiviert |1|202|196|2809|15|9|
| Schreiben deaktiviert |2|33|33|2554|1|1|
| Strukturelle Entwicklung |1|192|159|2701|10|12|
| Strukturelle Entwicklung |2|33|33|2560|2|0|

Die Referenzen stammen aus der ersten Reihe mit gleichen Starts
16530–16532. Beim ersten Zeitschema stimmen dort 2.892 erste
Buchstaben. Die Folgen trainieren das Netz jeweils neu. Die
unterschiedliche Zahl von Zielen verändert auch die Lernaufgabe.
Aus den Abständen zwischen den Zeilen lässt sich kein reiner
Buchstabierfehler ablesen. Ein einzelnes Zeichen ist hier nur eine
Vorstufe, die ausführliche deutsche Antwort bleibt das Ziel.

Weitere Beobachtungen aus den drei Starts

* Zusätzliche Wiederholung der Fälle mit einer einzigen geänderten
  Silbe bringt keinen Gesamtgewinn. In der zweiten Hälfte wird jede
  solche Folge 50-mal, jede übrige 16-mal gezeigt. Die erste Hälfte
  bleibt unverändert. Die geübten Fälle werden so unterschiedlich
  häufig, das Gesamtbudget bleibt gleich.
* Das Abschalten der synaptischen Schreibvorgänge bei zwei Takten
  führt zu einem deutlichen Rückgang. Schon bei geübten Namen
  sind nur 34 von 918 Gruppen vollständig richtig. Bei einem Takt
  gelingt der kleine Zugewinn bei neuen Gruppen mit gleichzeitig
  mehr als hundert unzulässigen Ausgaben.
* Der Graph mit struktureller Entwicklung wächst von 104 auf 136
  Neuronen, von 2.220 auf 2.950 Synapsen. Bei einem Takt sind 212
  Fortsetzungen keine der beiden Zielantworten, darunter 131 Mischungen
  wie `hellt.`. Die Varianten mit Entwicklung sind in beiden Zeitplänen
  schwächer als die jeweilige Referenz.
* Ohne Hinweis erzeugen die Graphen mit nur einem Zielzeichen bei
  allen 36 Fragen ein zulässiges Zeichen. Jedes davon passt zu genau
  einer von zwei möglichen Tierarten. Daraus folgt kein Wissen über
  die tatsächliche Zuordnung.

## Nachvollziehen

[Prüfer und Trainingsplan](tools/dialog_word_german_output.py) ·
[30 Verläufe und Antworten](dialog-words/german-output.json.gz)

Je Graph 5.052.672, 5.170.176 oder 5.640.192 Übergänge bei einem,
zwei oder sechs Zielzeichen. Je zwei bzw. ein zusätzlicher Takt vor
der ersten Antwort bei einem bzw. zwei Takten je Reiz.
Zusammen 9.660,8 CPU-Sekunden Training, 1.104,5 CPU-Sekunden Prüfung
und 1,0 CPU-Sekunden Einfrieren. Höchster RSS je Kindprozess 135.676 KiB.

~~~sh
pruefer=docs/benchmarks/tools/dialog_word_german_output.py
python3 -B "$pruefer" docs/benchmarks/dialog-words/german-output.json.gz
cargo build --release --locked --example neural_dialog --features checkpoint
ziel=$(mktemp -d)
python3 -B "$pruefer" "$ziel/antwort.json.gz" --train "$ziel/train" \
  --binary target/release/examples/neural_dialog --jobs 4
~~~
