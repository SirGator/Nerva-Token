# Die Antwort schrittweise lernen

Das [Protokoll](dialog-words-german-stages-protocol.md) fragt, ob
sich die erste Entscheidung beim Übergang zum ganzen Verb erhalten
lässt. Bei zwei Takten pro Zeichen gelingt das am besten, wenn
ab dem Fine-Tuning **nach jedem Update zwischen erstem Buchstaben
und vollständigem Verb gewechselt wird**. Bei einem Takt gelingt unter
keinem der sechs Pläne eine einzige vollständige Gruppe.

Aufgabe wie im [deutschen Satzversuch](dialog-words-german.md).
Ein passendes Verb setzt voraus, dass das Modell zwei neue Namen
auseinanderhält und die Tierart des jeweils erfragten Namens nutzt.
Bei allen acht Kombinationen einer Gruppe muss die richtige Folge
`bellt.` oder `heult.` einschließlich Punkt frei entstehen. Bei den
Spalten »Anfang« werten wir nur das erste Zeichen aller acht Antworten.

| Plan ab Update 2.449 | Anfang, T1 | Ganz, T1 | Anfang, T2 | Ganz, T2 | Einzelantworten T2 /3.168 |
|---|---:|---:|---:|---:|---:|
| Erst kurz, dann lang | 5 | 0 | 101 | 101 | 2.610 |
| Vier Längen | 19 | 0 | 119 | 119 | 2.644 |
| Wechsel nach jedem Update | 101 | 0 | 310 | 309 | 3.051 |
| Gemischte Batches | 114 | 0 | 204 | 202 | 2.878 |
| Erst lang, dann kurz | 94 | 0 | 281 | 0 | 0 |
| Zwei längere Wechsel | 3 | 0 | 142 | 142 | 2.697 |

Je 396 Gruppen, drei Entwicklungsstarts 16530–16532. Die erste Hälfte
ist je Taktung und Start bis zu den Prüfsummen der vier Zwischenstände
identisch. Die Kriterien wurden vorab explorativ festgelegt.

Bei T2 und Wechsel nach jedem Update gelingen 88, 111 und 110 der
jeweils 132 Gruppen. Bei gleicher Anfangssilbe sind es insgesamt
11/36, bei gleicher Endsilbe 27/36, bei vertauschten Silben 22/36,
bei den übrigen Namen 249/288. Ohne Hinweis gelingt nur in 19 von 36
Fällen überhaupt ein gültiges Verb, wobei es keine eindeutige Lösung
gibt. Mit nur einer Definition für den abgefragten Namen gelingen
36/36 Gruppen mit beiden Tierarten.

Die Reihenfolge der beiden Antwortlängen ist relevant. Beim Abschluss
mit kurzen Zielen sind in 281 Gruppen alle ersten Buchstaben richtig,
doch keine der 3.168 Antworten bildet ein gültiges vollständiges Verb.
Umgekehrt kann eine große Zahl richtiger Einzelantworten darüber
hinwegtäuschen, wie wenige Paare in allen Belegungen gelingen.

Die historische Übung mit ausschließlich ganzen Antworten erreichte
259/396 bei T2 und 185/396 bei T1. Hier verwenden wir je Netz 264.384
statt 705.024 überwachte Übergänge bei gleich vielen Fragen. Die
Einsparung betrifft vor allem die Fortsetzungen. Die Eingaben müssen
weiterhin vollständig verarbeitet werden. Der [Folgeversuch](dialog-words-german-check-protocol.md)
prüft die Unterschiede mit unabhängigen Starts.

## Aufwand

Die 36 Trainingsprozesse benötigten 13.295,90 CPU-s, die Prüfungen
1.572,91 CPU-s und das Einfrieren 1,26 CPU-s. Höchster RSS je
Prozess 132.784 KiB. Je Graph 104 Zellen, 2.220 Kanten und 5.199.552
Übergänge sowie die stillen Schritte vor der ersten Antwort.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_german_stages.py \
  docs/benchmarks/dialog-words/german-stages.json.gz
~~~

Für neue Läufe eine freie Archivdatei sowie `--train FREIER_ORDNER
--binary NEURAL_DIALOG --jobs 2` angeben.
