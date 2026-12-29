# Welche Erfahrung macht die Eigenschaft eines neuen Namens bestimmbar?

Wir ändern die Bedeutung zweier bekannter Kategorien zwischen zwei
Lernwelten. **Eine erfolgreiche Zuordnung mit einem Namen lässt sich
hier nur teilweise auf zwei Namen übertragen.** Mit regelmäßiger
Einzelübung gelingen 72/72 einzelne Gegenproben, bei zwei Namen
1.943/3.168 Fragen und 0/396 vollständige Gruppen in beiden Welten.
Übt das Netz dieselben Kategorien von Anfang an mit zwei anderen
Namen, gelingen 335/396 Gruppen mit den neuen Namen.

## Drei getrennte Fragen

* **Ohne Hinweis.** Zur Eingabe `?AB` sind beide Eigenschaften
  möglich. Dieselbe Antwort wird gegen beide Belegungen gewertet.
  Damit ist höchstens die Hälfte richtig. Ein ungültiges Wort
  scheitert an beiden. Die Versuchsanordnung belohnt kein Raten
  und enthält keine Unterrichtsbeispiele für eine Antwort „unbekannt“.
* **Bekannte Operation.** Ob `AB` und `BA` gleich sind, ist ohne
  weitere Information entscheidbar. Die [Gleichheitsprüfung](dialog-words-equality.md)
  erfordert eine andere Leistung als die Zuordnung einer Eigenschaft.
* **Gelerntes Merkmal im neuen Kontext.** In beiden Welten stehen
  X und Y für `1.` und `2.`. In Welt 12 stehen auch M und N für
  `1.` und `2.`, in Welt 21 für `2.` und `1.`. Die Frage
  `ABM|CDN?AB` hat deshalb in den beiden Welten verschiedene
  Zielantworten, obwohl die Eingabe Zeichen für Zeichen identisch
  ist. Die Antwortzeichen stehen in keiner Frage.

Ein Port pro sichtbarem Zeichen, 32 innere Zellen, 15 Eingangs-
und 15 Ausgangszellen, 1.149 Synapsen, ein Takt je Zeichen und
zwei freie Takte vor der ersten Antwort. Der Graph erhält keine
Kennung der Welt. Die Lerndaten unterscheiden sich zwischen den
Welten nur in den verlangten Fortsetzungen. Bei fehlender Übung
von M und N sind die trainierten Inferenzgraphen in beiden Welten
bytegleich. Kein externes Nachschlagen und keine Ausgabemaske.

## Lernbedingungen

Wir verwenden die drei Entwicklungsstarts 16530 bis 16532 mit je
18 geübten und zwölf neuen Namen aus sechs bekannten Buchstaben.
Beide Leserichtungen gehören zum selben Teil. Bei jeder Doppelaufgabe
stellen wir für jede der vier Belegungen beide Fragen. Eine Gruppe
ist vollständig, wenn alle acht Antworten in **beiden Welten**
einschließlich Punkt richtig sind. Das sind 16 korrekte Fortsetzungen
derselben beiden Namen in derselben Reihenfolge.

* **Kategorie** übt zunächst `M?` und die drei anderen Kategorien.
  **Einzelname** übt etwa `ABM?AB` mit jeweils einer Kategorie.
  **Beides** teilt die Vorübung auf. Danach werden mit zwei Namen
  ausschließlich X und Y verwendet.
* Bei jeder dieser drei Varianten enthalten 1.224 der 4.896
  Updates die Vorübung. Sie kommt entweder zuerst oder über den
  ganzen Lauf verteilt in jedem vierten Batch vor. Die Vergleichsarme
  haben nachweislich dieselben Batches in unterschiedlicher Reihenfolge.
  Von den übrigen 3.672 Updates dienen 1.224 dem Unterscheiden
  verschiedener Eigenschaften, danach werden alle Belegungen geübt.
* **Direkt** übt X/Y und M/N gleich häufig mit je zwei Namen.
  **Ohne M/N** übt nur X/Y. Beide verwenden 2.448 Updates für
  verschiedene Eigenschaften und 2.448 für alle Belegungen.
  Im Test sind stets beide Namen neu.

| Übung | M/N allein / 6 | M/N bei einem Namen / 72 | X/Y vollständig / 396 | M/N Fragen beidseitig / 3168 | M/N vollständig / 396 |
|---|---:|---:|---:|---:|---:|
| Kategorie zuerst |0|24|16|0|0|
| Einzelname zuerst |0|0|3|1577|0|
| Beides zuerst |0|0|14|1033|0|
| Kategorie verteilt |6|0|312|563|0|
| Einzelname verteilt |0|72|241|1943|0|
| Beides verteilt |0|72|300|1727|0|
| Direkt |0|43|348|3071|335|
| Ohne M/N |0|0|385|0|0|

Die reine Kategorieübung löst nach 1.224 Updates alle sechs
Gegenproben. Am Ende sind es bei anschließender Doppelübung null
und bei verteilter Wiederholung sechs. Die Einzelübung zeigt
denselben Unterschied mit 72 Gegenproben. Umgekehrt kann der direkt
trainierte Graph die Doppelaufgabe lösen, obwohl er die isolierte
Kategoriefrage nicht beherrscht. Die Leistung ist an die Form der
Erfahrung gebunden. Ein Test der isolierten Frage ist daher nur
ein Hinweis auf eine mögliche Vorstufe.

## Was begrenzt die Übertragung?

| Übung | Gleiches Merkmal / 1584 | Verschiedene Merkmale, erste Frage / 792 | Zweite Frage / 792 | Unveränderte Antwort zwischen Welten / 3168 |
|---|---:|---:|---:|---:|
| Einzelname zuerst |1577|0|0|321|
| Einzelname verteilt |1533|308|102|898|
| Beides verteilt |1382|298|47|693|
| Direkt |1584|741|746|97|
| Ohne M/N |0|0|0|3168|

Nur die ersten drei Spalten verlangen richtige Antworten in beiden
Welten. Die letzte Spalte zählt jede unveränderte Antwort. Bei
verschiedenen Eigenschaften muss das Netz zugleich die richtige
Zuordnung und die Frage berücksichtigen. Keine der Übertragungsvarianten
ohne vorherige Doppelübung von M/N löst alle vier Konfliktfragen
einer neuen Gruppe in beiden Welten. Beim direkten Training gelingt
das in 335 Gruppen. Für die mehrdeutigen Eingaben ohne Hinweis
liegen die Ergebnisse je nach Übung zwischen 0 und 48 von 144
möglichen Einzeltreffern. Die theoretische Obergrenze ist 72.

Die [Lean-Aussagen](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md)
geben für \(n\) Fragen mit unterschiedlichen Zielantworten,
\(h\) Einzeltreffern, \(p\) beidseitigen Treffern und \(u\)
unveränderten Antworten die Schranken \(2p \le h \le n+p\) und
\(p+u\le n\). Die Auswertung prüft sie. Beispielsweise ergeben sich
bei der verteilten Einzelübung 4.948 Einzeltreffer, 1.943 beidseitige
Treffer und 898 unveränderte Antworten. Die Zahlen sind deskriptiv.
Die 3.168 Fragen sind keine 3.168 unabhängigen Trainingsläufe.

## Aufwand und Nachprüfung

[Antworten, Prüfsummen und Messungen](dialog-words/worlds.json.gz).
48 Graphen, je 117.504 Folgen und 235.008 Zielzeichen. Die Zahl der
Übergänge beträgt 1.057.536 bei Kategorieübung, 1.175.040 bei
Einzelübung, 1.116.288 bei beidem und 1.292.544 bei ausschließlicher
Doppelübung. Pro Lauf kommen 235.008 freie Takte hinzu. Insgesamt
1.178,53 CPU-s Training, 297,99 CPU-s Auswertung und 0,86 CPU-s Export.
Maximaler RSS je Prozess 65.888 KiB, bis zu vier Trainingsprozesse
auf dem Ryzen 9 7900X.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_word_worlds.py" docs/benchmarks/dialog-words/worlds.json.gz
python3 -B -m unittest discover -s "$tools" -p test_dialog_word_worlds.py
cargo build --release --locked --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$tools/dialog_word_worlds.py" "$root/worlds.gz" \
  --binary target/release/examples/neural_dialog --train "$root/run"
~~~

Der [Anschlussversuch mit vier Kombinationen](dialog-words-category-pairs.md)
hält die Häufigkeit jeder Kategorie pro Position und Namenpaar konstant.
Er trennt das Üben einer Kategorie an beiden Positionen vom gemeinsamen
Auftreten zweier Kategorien in derselben Frage.
