# Zuordnungen mit einem Operator am Ende

Diese Reihe prüft, ob sich die Befunde zur [ersten Aufgabenform](../confirmation/README.md)
auf eine andere Darstellung derselben Lernaufgabe übertragen. Sie
verwendet die [Variablengrammatik](../../recovery-variables.md) mit
Zuweisungen und einer abschließenden Frage. Ein gesonderter Interpreter
prüft die Bedeutung der Aufgaben beim Anlegen der Daten. Die freie
Antwort des Netzes besteht aus zwei Zeichen. Jede Abweichung zählt.

Das [Lernbudget](../confirmation/README.md#lernbudget-und-messaufwand)
trennt Beispiele, Zielzeichen, Netztakte und gemessene Prozesszeiten.
Die [Verlaufsprüfung](../confirmation/README.md#ununterbrochener-erhalt-und-spätere-rückkehr)
unterscheidet durchgehend richtigen Abruf von späterer Rückkehr.
Die [Prüfung einzelner Buchstaben](../spelling.md) untersucht
Zuweisungen und Verweise getrennt.

## Was an den beiden B-Abschnitten gleich ist

Nach dem ersten Lernen von A werden Modell und Trainingszustand
gesichert. Die beiden B-Übungen mit acht und 16 Durchgängen beginnen
jeweils an diesem A-Stand mit zurückgesetztem Optimierer. Die längere
B-Übung nutzt dieselben Namen und Ziele. Sie verlängert zugleich die
einzelnen Lernphasen. Ein Vergleich bei identischer Lernrate an jedem
absoluten Schritt wäre ein weiterer Versuch.

Nur für die kürzere B-Übung gibt es zusätzliche Vergleichsarme.
Vier Vorgeschichten gehen den drei kurzen Übungen voraus. Die alte
Zuordnung wird einmal mit bisherigen Beispielen und einmal auf
unbenutzten Namen geübt. Die dritte Übung verwendet diese unbenutzten
Namen mit einer neuen Zuordnung. Bei den Aufgaben A, A′ und der
neuen Kategoriezuordnung ist die Bedeutung des ersten und zweiten
Kategoriezeichens zwischen den Welten vertauscht. Für B gelten in
beiden dieselben Ziffern. Die Gegenproben halten beide Welten beim
Auswerten zusammen. Die zwei zusätzlichen Varianten mit erneuter
A-Übung innerhalb von B verwenden dieselben Batches in unterschiedlicher
Reihenfolge.

## Technische Probe

Der [separate Ordner](practice/) gehört ausschließlich zum
Technikstart 18704. Er hat acht A-Durchgänge. Der Hauptlauf verwendet
48. Die technische Probe prüft dieselben Zweige, Messzeitpunkte,
Zusatznamen und die Übernahme des Ausgangsgraphen für den langen
B-Abschnitt. Kein Ereignis aus 18704 fließt in die Bestätigungswerte
ein. Die Auswertung weist sowohl fehlende reguläre Starts als auch
eine Mischung mit der Probe zurück.

Die technische Ausführung umfasste 40 Zweige, [680 neu aus den
gespeicherten Zuständen exportierte Modelle](practice/grid.jsonl),
1.078 reguläre Messungen und 130 zusätzliche Messungen auf Kopien.
Alle 49.152 Updates, 2.359.296 bewerteten Zeichen und 18.063.360
Übergänge ließen sich den tatsächlich erzeugten Lektionen zuordnen.
Die protokollierten Prozesse benötigten zusammen 1.445,84
CPU-Sekunden. Die maximale Speichermessung eines einzelnen
Prozesses betrug 88.204 KiB.

| Archiv je Block | Inhalt |
|---|---|
| `assign-*.json.gz` | Je Welt 19 Lernzweige mit Kurven und ungefilterten Antworten |
| `longer-*.json.gz` | Zusätzlicher B-Abschnitt mit 16 Durchgängen samt Prüfsumme seines Ausgangsarchivs |
| `frozen-*.json.gz` | Eingriffe auf getrennten Modellkopien, Zeitvariation, Wiederholung ohne Updates und neue Namen |
| `summary-*.json.gz` | Aus den drei Archiven neu berechenbare Einzelstatistiken je Start |
| `mixed-*.json.gz` und `transfer-*.json.gz` | [Gesonderte Prüfung](../mixed-names.md) an Paaren aus einem üblichen und einem verdoppelten Namen |
| `spelling-*.json.gz` | Gegenproben mit gleichen Anfangs- und Endbuchstaben in neuen Kombinationen |
| `output-*.json.gz` | [Wirkung der Zuordnung vor der ersten freien Antwort](../output.md) |
| `cells-*.json.gz` | Zwei Zellen gleicher Polarität, Kalibrierung, Kontaktlisten und freie Testantworten mit temporären Sperren |

Die eingefrorenen B-Kontrollen spielen alle B-Prompts, beide
Wartetakte und das erste Zielzeichen der Lernbeispiele durch. Der
anschließende Test beginnt in einer neuen Sitzung. Die Kontrollen
zur Parameterübernahme übertragen auf Kopien jeweils einen Teil des
A-Modells zurück. Das ist zusätzliche Information. Die vollständige
Übernahme muss die Antworten von A liefern, die Eigenübertragung und
die Wiederholung ohne Sperre müssen das jeweilige B-Modell reproduzieren.
Die Zeitproben fügen eine Pause unmittelbar vor der dreistelligen
Frage ein oder ändern die Wartezeit bis zur ersten Ausgabe.
Der zusätzliche Namenstest ersetzt die acht neuen Testnamen durch
acht zuvor unbenutzte doppelte Buchstaben.

## Wirken zwei Zellen unterschiedlich auf Fakten und Übertragung?

Die [ergänzende Prüfung](../../tools/recovery_assignment_cells.py)
übernimmt die [Auswahl und die Kontaktlisten](../../tools/recovery/paired_cells.py)
der ersten Untersuchung. Sie arbeitet nur am Grundversuch mit acht
B-Durchgängen. Je Lernwelt bestimmt die A-Validierung zwei innere
Zellen gleicher Polarität mit möglichst unterschiedlichem Einfluss
auf Regel- und Faktentreffer. Die Prüfung vergleicht auf dem Test
die Unterbrechung je einer Quelle für dieselben Zielzellen. Sie
umfasst auch Sperren nur an inneren Zielen, nur an Ausgabezielen,
an allen Kontakten einer Quelle und an beiden Quellen gemeinsam
für die geteilten Ziele. Nach der Freigabe müssen alle ursprünglichen
Antworten wiederkehren.

Im technischen Beispiel 18704 haben die ausgewählten Zellen in
Welt 12 genau 14 gemeinsame Ziele und in Welt 21 genau 15. Die
Auswahl gibt keine Garantie für die Richtung am Test. So ist nach
dem kurzen A-Abschnitt der Anteil richtiger Regelfragen auf neuen
Namen bei Sperre von r mit 68,5 % sogar etwas höher als bei Sperre
von f mit 67,6 %. Diese Zahlen gehören allein zum Test des Verfahrens.
Die Zusatzprüfung benötigte 118 Aufrufe mit 200.064 freien Antworten
und insgesamt 56,56 CPU-Sekunden. Die Ausgabe der Graphstruktur
zählt getrennt von den freien Antworten.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/assignments
python3 -B "$tools/recovery_assignment_cells.py" "$p/practice" --practice --all
python3 -B "$tools/recovery_assignment_cells.py" "$p" --report
~~~

Der erste Befehl überprüft die technische Probe und gibt die
Einzelbeiträge aus. Der zweite verlangt alle 24 unabhängigen Starts
der Variablenform. Die [erste Studie](../confirmation/README.md)
hat für den entsprechenden Zellvergleich 16 unabhängige Starts
nach einer eigenen Entwicklungsmenge. Keine Startnummer kommt in
beiden Gruppen vor.

## Aus Archiven nachrechnen

Für die vollständigen 24 Starts zeichnet das folgende Programm die
gepaarten Vergleiche je Start und die Kurven der kurzen Übung. Die
[Legende](../confirmation/README.md#auswertung-im-wurzelverzeichnis-von-nerva_tokens)
ist für beide Aufgabenformen gleich. Diese Abbildungen benötigen Matplotlib.

~~~sh
p=docs/benchmarks/recovery/assignments
python3 -B docs/benchmarks/tools/recovery_study_figures.py "$p" "$p/figures" --variables
~~~

Alle Aufrufe erfolgen ab dem Wurzelverzeichnis von Nerva_Tokens.
Die unabhängige Gegenrechnung am Ende benötigt nur die
Standardbibliothek von Python. Die anderen Befehle verwenden auch NumPy.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/assignments
d="$p/practice"
export OPENBLAS_NUM_THREADS=1
python3 -B "$tools/recovery_assignments.py" "$d" --practice --deep
python3 -B "$tools/recovery_assignment_probes.py" "$d" --practice
python3 -B "$tools/recovery_assignment_compile.py" "$d" "$d" --practice
python3 -I -S -B "$tools/recovery_raw_audit.py" "$d" --variables --starts 18704
python3 -B "$tools/recovery_assignment_results.py" "$d" --cases 18704 --probe AB/pause4 --prompt 'HA=M|EG=M|HA!'
python3 -B -m unittest discover -s "$tools" -p 'test_recovery*.py'
~~~

Der vorletzte Befehl liefert eine Einzelantwort mit Prüftext, Sollwert,
Rohantwort, tatsächlich angelegter Pause, Welt, Lernphase, Zählerstand
und Prüfsumme. Mit `--probe drive/AB16` lässt sich am selben Beispiel
die Kontrollgeschichte mit 98.304 B-Beispielen ohne Update prüfen.
Verwende stattdessen `--arm AB16` für die regulären Messungen im
längeren B-Abschnitt. Ohne `--prompt` erscheinen alle Antworten der
gewählten Messung.

## Modelle neu erzeugen

Baue die beiden CPU-Stände wie in der [Bauanleitung](../confirmation/README.md#erneute-erzeugung)
und setze `training` und `instrument` auf die dort beschriebenen Dateien.
Die Ausgabepfade unter `d` werden neu angelegt. Eine Wiederaufnahme
mit denselben Einstellungen überprüft die abgeschlossenen Zweige.

~~~sh
d=$(mktemp -d)
python3 -B "$tools/recovery_assignments.py" "$d" --practice --binary "$training" --jobs 2
python3 -B "$tools/recovery_assignment_probes.py" "$d" --practice --binary "$instrument" --jobs 2
python3 -B "$tools/recovery_assignment_cells.py" "$d" --practice --binary "$instrument" --jobs 2
python3 -B "$tools/recovery_assignment_compile.py" "$d" "$d" --practice --deep
python3 -B "$tools/recovery_grid.py" --binary "$training" --models "$d" "$d/assign-18704.json.gz"
python3 -B "$tools/recovery_grid.py" --binary "$training" --models "$d/dose-16" "$d/longer-18704.json.gz"
~~~

Der [Bau der Zweige](../../tools/recovery/assignment_study.py) vergleicht
neben den Exporten die Prüfsumme des übernommenen Trainingszustands.
Die [eingefrorenen Eingriffe](../../tools/recovery/assignment_probes.py)
prüfen den vollständigen Eingabestrom je Variante und alle neutralen
Antworten. Die [Auswertung](../../tools/recovery/assignment_scores.py)
nutzt dieselben Definitionen der Treffer, Gegenproben, Wiederlernziele
und Beobachtungsgrenzen wie die erste Aufgabenform. Der
[unabhängige Leser](../../tools/recovery_raw_audit.py) prüft den
Einzelerhalt bei beiden B-Dauern sowie die kurzen Lernzeiten der
Grundbedingung auf einem zweiten Rechenweg.
