# Fortlaufender Textbetrieb aus gespeicherten Graphen

**Alle 40 Modelle lösen je 8.192 zufällig angeordnete Aufgaben.** Pro
Modell sind das 16.384 Eingabe- und 16.384 frei erzeugte Tokens. Jede
Zeile liefert zwei unmittelbar benachbarte Hinweise. Die Fortsetzung
besteht aus einer Farbe und einem Punkt. Die 327.680 richtigen Folgen
messen die Stabilität über viele Wiederholungen in einer kleinen Welt
mit vier bekannten Eingaben. Sie erlauben keine Aussage über das
Verständnis langer Texte.

## Selbst ausprobieren

Das Beispiel trainiert ein Direktmodell mit fünf Eingabe- und fünf
Ausgabeneuronen und speichert es mit den zugehörigen Kontrollmodellen
in einem neuen Ordner. Das Vokabular ist weiß, schwarz, gleich, anders
und Punkt. Die erste Zuordnung folgt der wörtlichen Bedeutung der
beiden Anweisungen. Die zweite kehrt sie um.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
bin=target/release/examples/neural_signal
dir=$(mktemp -d)
"$bin" --local-pairing switch export-stream 15934 0 "$dir/model"
printf 'weiß anders\nschwarz gleich\nweiß gleich\n' |
    "$bin" --stream-words "$dir/model/local.nvt" damped 2
~~~

Die drei Antworten lauten `schwarz.`, `schwarz.` und `weiß.`. Für interaktiven
Betrieb den letzten Befehl ohne Pipe ausführen. Jede Zeile geht an
dieselbe Sitzung. Die eigene Ausgabe wirkt auf die nächste Zeile.
Nur der aktuelle Text und seine Fortsetzung werden beim Verarbeiten
vorgehalten. Für eine andere Zuordnung die 0 beim Export durch 1
ersetzen und einen neuen Ordner angeben.

Das Profil wird beim Laden ausdrücklich gewählt. Die Datei enthält
den Graphen, langfristige Parameter, Portzuordnung und Vokabular.
`damped` aktiviert die [lokale Schreibregel](direct-local-traces.md)
mit den Koeffizienten 0,13 / −12 / −8. `reference` aktiviert das bisherige
Profil. `--complete` bleibt für einzelne unabhängige Prompts erhalten.
`--logits` nach der Anzahl gibt pro gewähltem Wort den Zählerstand nach
Rückführung und die Ausgabewerte vor Rückführung aus. Für CUDA das
Feature `cuda` ergänzen und vor `--stream-words` die Option `--device 0`
einfügen.

## Wie wichtig ist die konkrete Wahl der hemmenden Quellen?

Die [vorab festgelegten Eingriffe](direct-local-live-protocol.md) werden
jeweils vor dem Speichern vorgenommen. Der Export prüft nach erneutem
Einlesen jeden Kontakt mit seiner ID, Quelle, Polarität, Zielzelle,
Stärke und Sperre. Grundlage sind 20 neue Graphen (15934 bis 15953),
je zwei Wörterbücher und je 256 fortlaufende Aufgaben pro Eingriff.
Die letzte Spalte verwendet den vereinbarten Temperaturfaktor 0,09375
auf den Logits der direkten Ausgabe. Sie misst die Sicherheit bei der
Farbentscheidung. Die Ausgaben selbst sind ungefilterte Maxima.

| Eingriff | Ganze Folgen / 10.240 | Mittlere Wahrscheinlichkeit der richtigen Farbe |
|---|---:|---:|
| Gelernte Schaltung | 10.240 | 0,99502 |
| Bisheriges Schreiben | 1.553 | 0,15155 |
| Zufällige Quellwahl beim Lernen | 3.960 | 0,39343 |
| Neue E gesperrt | 267 | 0,24265 |
| Neue I gesperrt | 9.964 | 0,97061 |
| Alte innere E gesperrt | 5.359 | 0,94617 |
| Alte innere I gesperrt | 4.851 | 0,50759 |
| Rückwirkung der Ausgänge gesperrt | 10.240 | 0,99477 |
| Neue I vertauscht, Ziehung 1 | 8.406 | 0,81313 |
| Ziehung 2 | 8.636 | 0,88472 |
| Ziehung 3 | 7.790 | 0,78714 |
| Ziehung 4 | 7.586 | 0,74829 |

Bei gleicher Stärke und gleichen Empfängern gewinnt die gelernte
Anordnung der neu gebildeten hemmenden Kontakte gegen das Mittel der
vier Vertauschungen auf allen 20 Graphen. Der Abstand von **0,18670**
übertrifft die verlangten 0,03. Die einfache Sperre kostet lediglich
276 vollständige Antworten. Die Wahl der Quelle ist also vor allem im
Vergleich zu falsch platzierter Hemmung wichtig. Die Aktivität der
einzelnen Ersatzquellen war hier nicht angeglichen. Der Versuch mit
[Sensory](https://github.com/SirGator/NERVA_Modell/blob/main/research/token_ports/refinement-sources.md)
kontrolliert zusätzlich die mittlere Aktivität, mit anderem Ergebnis
auf einer anderen Aufgabe.

## Hardwarevergleich und Grenzen

Auf der RTX 3060 wurden beide Wörterbücher von 15934 nochmals über
je 8.192 Aufgaben durchlaufen. Alle 32.768 gewählten Tokens stimmen
mit den CPU-Läufen überein. Maximale absolute Logitabweichung 0,030518
und 0,034363. Die [Diagnose der Abweichungen](direct-local-drift.md) prüft auch den lokalen Zeitgeber.

| Prozessgruppe | Summe Laufzeiten in s | CPU-Sekunden | Höchstes RSS in KiB |
|---|---:|---:|---:|
| 40 Trainings- und Exportprozesse | 229,32 | 227,81 | 19.744 |
| 40 lange CPU-Sitzungen | 148,23 | 147,31 | 39.488 |
| 440 kurze CPU-Kontrollen | 50,90 | 50,38 | 39.488 |
| Zwei lange CUDA-Sitzungen | 6,73 | 6,67 | 264.180 |

Die Dateien der 40 Hauptmodelle belegen je 271.412 bis 273.432 Bytes.
Laufzeiten enthalten Dateioperationen, Programmstart, eine zusätzliche
Beobachtung zur Protokollierung und die Ausgabe aller Logits. Auf CPU
liefen bis zu sechs Prozesse parallel. GPU-Sitzungen liefen nacheinander.
RSS kann den Start über Python einschließen und erfasst keinen VRAM.
Dieser Versuch eignet sich nicht für einen direkten Hardwarevergleich.

[Messungen](direct-local-live) mit vollständigen Logits. Das Programm
erzeugt die Eingabefolge aus dem Startwert, prüft die Zeitachse und
berechnet alle Sieger erneut. Für die erneute Erhebung werden CPU, CUDA
und ein neuer Zielordner benötigt.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_live.py
cargo build --locked --release --example neural_signal --features checkpoint,cuda
python3 -B docs/benchmarks/tools/direct_local_live.py --collect /tmp/new-live --jobs 6
~~~
