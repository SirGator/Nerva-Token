# Wirkt die Frage auf die erste unterschiedliche Antwortstelle?

Die [frei erzeugten Antworten](dialog-gate.md) zeigen, wie häufig
der Graph eine Aufgabe vollständig löst. Hier prüfen wir zusätzlich
die Wirkung einer Änderung am Eingang auf die Verteilung einzelner
Ausgabeneuronen. **Das ist eine Diagnose mit vorgegebenem Präfix.**
Kein Messwert hier zählt als vollständig erzeugte Antwort.

## Messung

Jedes Paar enthält zwei Fragen mit verschiedenen richtigen Antworten A
und B. Das Modell verarbeitet jede Frage und danach den Antwortmarker.
Es bekommt ausschließlich die übereinstimmenden Antworttokens vor der
ersten Abweichung. Wir beobachten alle regulären Ausgabeneuronen
an dieser Stelle. Damit geht keine der beiden Alternativen als Hinweis
in den Zustand ein. Die Antwortlänge ist bei gemeinsamen Präfixen
durch das normale Endesymbol berücksichtigt.

Für die zwei nächsten Symbole a und b ermitteln wir die Logitdifferenz
L = Logit(a) − Logit(b). `Δ = L(Frage A) − L(Frage B)` misst die
Verschiebung des logarithmierten Chancenverhältnisses. Ein positiver
Wert bedeutet eine Verschiebung zugunsten der richtigen Alternative.
Es kann weiterhin ein drittes Token am wahrscheinlichsten sein.
„Bevorzugt“ verlangt L(A) > 0 und L(B) < 0. „Gewinnt“ verlangt
jeweils den richtigen Spitzenwert im gesamten Vokabular. Beide
Kennzahlen erfordern beide Richtungen des Paars.

## Entwicklungsgraph 16452 mit Startwerten (−1, 4, −0,5)

| Kontrast | Form | Paare | Δ positiv | Median Δ | Bevorzugt | Gewinnt |
|---|---|---:|---:|---:|---:|---:|
| Name | geübt |64|64|11,09|64|13|
| Name | neu |64|64|3,13|39|0|
| Zahl | geübt |64|63|10,20|52|45|
| Zahl | neu |64|61|8,82|50|30|
| Operator | neue Kombination |12|12|13,02|12|12|
| Operator | neue Form |12|12|1,92|2|1|
| Früher oder jetzt | neue Kombination |16|12|1,27|5|5|
| Früher oder jetzt | neue Form |16|7|−0,44|1|0|

Die Namens- und Zahlenfragen betreffen JSON mit den Schlüsseln
`name` und `nr`. Hier werden dieselben Wort-Zahl-Paare in den
geübten und neuen Formulierungen geprüft. 128 von 128 Ziffern-IDs
stehen bereits in der Frage, bei den hier geprüften Namen keine
der 128 ersten abweichenden IDs. In diesem Vokabular verschmilzt
das führende Leerzeichen im Text häufig mit dem Wort. Das macht
eine gemeinsame Kodierung zu einer prüfbaren Hypothese. Auch
ohne identische IDs lässt sich eine Verschiebung nachweisen.

Bei neuen Namensfragen gewinnt in allen 128 Einzelfällen ein
anderes Token. Bei der Zahl gewinnen 84 von 128 erwarteten IDs,
davon 30 vollständige Paare. Dies geschieht nach korrekter Vorgabe
von Anfang, erstem Feld und zweitem Schlüssel. Die freien Antworten
dieser neuen Form haben 0/160 vollständige Treffer. Ein Erfolg am
zweiten Wert setzt hier bereits eine erhebliche Hilfestellung voraus.

## Eingriffe direkt vor dem Antwortmarker

| Verbleibender Zustand | Name neu, beide bevorzugt /64 | Zahl neu, beide bevorzugt /64 | Zahl neu, beide gewinnen /64 |
|---|---:|---:|---:|
| Alles |39|50|30|
| Zellaktivität und Freigabehistorie |39|50|30|
| Nur synaptische Spuren |5|0|0|
| Nichts |0|0|0|

Bei ausschließlicher Löschung der schnellen Spuren betragen die
Medianwerte von Δ noch 3,13 und 8,80. Beim Reset der Aktivität
einschließlich Freigabehistorie sinken sie auf 0,036 und 0,031.
Der leere Zustand liefert immer identische Ausgaben für identische
Präfixe. Das zeigt, was am Eingriffszeitpunkt in diesem Graphen
wirksam ist. Die Spuren können die Zellaktivität vorher bereits
verändert haben und sich nach dem Eingriff erneut bilden.

In der [Referenz](dialog-contrast/reference.json.gz) ohne Zellregel
werden bei den neuen Namensfragen nur 4/64 Paare gegenüber der
Alternative bevorzugt, bei Zahlen 0/64. Mit [Startwerten (0, 8, −2)](dialog-contrast/current.json.gz)
erreichen die Werte 52 und 22, aber jeweils 0 vollständig gewonnene
Paare. Auch bei einer besseren relativen Bewertung muss der Graph
die Auswahl gegenüber dem übrigen Vokabular erlernen.

## Nachvollziehen

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_contrast.py" docs/benchmarks/dialog-contrast/mixed.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B "$tools/dialog_contrast.py" kontrolllauf.gz --model MODELL.nvt
~~~

Der [Versuch](tools/dialog_contrast.py) verwendet den getrennten
[Diagnosemodus](../../examples/neural_dialog/probe.rs). Die [Einzelwerte](dialog-contrast/mixed.json.gz)
enthalten die IDs von Frage und gemeinsamem Präfix sowie beide
Kandidaten, Spitzenwert-ID, Rang, Logits und logarithmierte
Normierungskonstante. Die Erzeugung und Reihenfolge der 2.496
Beobachtungen je Modell sind per Prüfsumme festgelegt. Die drei
CPU-Prozesse liefen parallel und dauerten für die Referenz 69,38 s,
für (−1, 4, −0,5) 62,82 s und für (0, 8, −2) 60,71 s. Der höchste
RSS-Einzelwert betrug 67.092 KiB.

## Folgetest mit eigenständigem Leerzeichen

Wir trainieren die Basis und das Netz mit Zellregel aus 16452
mit `--separate-spaces` neu. Alle übrigen Einstellungen und die
Fragen bleiben gleich. Durch die andere Tokenisierung können sich
Vokabular, Länge, Graphbelegung und Rechenaufwand ändern. Die
[Wiederholung](tools/dialog_spaces.py) misst die freien Antworten
und die gleichen Antwortpaare mit vorgegebenem gemeinsamen Präfix.
Insbesondere interessiert, ob ein jetzt auch in der Eingabe
vorkommendes unterscheidendes Token beim Namen in beiden Richtungen
den ersten Platz erreicht. Dies ist ein Entwicklungsversuch
mit bekannten Aufgaben.

~~~sh
python3 -B docs/benchmarks/tools/dialog_spaces.py /tmp/spaces.json.gz \
  --train /tmp/word-boundaries --probes /tmp/boundary-probes
~~~

### Ergebnis mit eigenständigem Leerzeichen

Für die 64 Namenspaare bei verändertem Wortlaut steht das erste
unterscheidende Token nun in **128 von 128** Einzelfragen. Bei der
Zellregel gewinnt es in acht Einzelfällen und in keinem vollständigen
Paar. Die vorgegebene korrekte Formatierung bis direkt vor dieses
Token reicht nicht für eine zuverlässige Ausgabe.

| ID im Eingabetext, Zellregel | Kontrast | Form | Δ positiv /64 | Median Δ | Beide bevorzugt /64 | Beide gewinnen /64 |
|---|---|---|---:|---:|---:|---:|
| Ja | Name | geübt |57|1,423|26|0|
| Ja | Name | neu |46|0,025|9|0|
| Ja | Zahl | geübt |64|2,577|43|11|
| Ja | Zahl | neu |59|0,195|12|1|

Bei der ursprünglichen Zellregel wurden auch ohne übereinstimmende
Namens-ID 39 neue Namenspaare in beiden Richtungen bevorzugt.
Mit der gemeinsamen ID sind es neun. Für die Ziffer wird bei neuer
Formulierung aus 30 vollständigen Siegen einer. Die freie Generierung
im gesamten Entwicklungssatz ergibt folgendes Bild.

| Zellregel | Leerzeichen | Neue Kombination /786 | Neuer Wortlaut /738 | Ausdrücke /96 | JSON /48 |
|---|---|---:|---:|---:|---:|
| Aus | Mit Wort verschmelzbar |392|178|4|0|
| Aus | Getrennt |328|131|0|0|
| An | Mit Wort verschmelzbar |538|43|87|9|
| An | Getrennt |474|64|40|2|

Die Anzahl der Neuronen bleibt bei 1.732 nach dem Training.
Die Portbelegung, die Anzahl der Übergänge (951.144 auf 1.272.876)
und die überwachten Tokens (255.000 auf 248.496) ändern sich.
Andere Wortteile und unterschiedliche zeitliche Abstände können
mitwirken. Eine gemeinsame Token-ID allein reicht hier nicht aus.

Die [Trainingsdaten zum Versuch](dialog-spaces.json.gz) enthalten
die Kurven und Antwortprotokolle. CUDA-Training ohne und mit Zellregel
dauerte 309,82 und 288,70 s, RSS 383.532 und 383.012 KiB, beobachtete
GPU-Spitzen 330 und 298 MiB. Die CPU-Proben [ohne](dialog-contrast/spaces-reference.json.gz)
und [mit](dialog-contrast/spaces-mixed.json.gz) Zellregel dauerten
101,20 und 91,15 s bei 67.364 und 66.784 KiB RSS.

~~~sh
python3 -B docs/benchmarks/tools/dialog_spaces.py docs/benchmarks/dialog-spaces.json.gz
~~~
