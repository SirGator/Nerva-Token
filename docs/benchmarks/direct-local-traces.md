# Aktive Kurzzeitspuren in langen Folgen

**Alle 40 Modelle lösen je 2.048 Aufgaben ohne Rücksetzung.** Dabei
werden die Kurzzeitspuren auch im letzten Abschnitt weiter beschrieben.
Bei der früheren Einstellung gerieten schon nach 256 Aufgaben 94,78 %
der Spuren von Eingangsneuronen an die zulässige Grenze. Mit den neuen
Koeffizienten erreicht in diesem Versuch keine Spur die Grenze.

Die vier bekannten Eingaben kombinieren eine Farbe und eine Anweisung.
Das Netz generiert jeweils eine Farbe und den Punkt frei und erhält
beide eigenen Ausgaben als nächste Reize. Ein Modell verarbeitet so
8.192 Tokens mit vier Schritten pro Token. Die Folge aus 16 Aufgaben
mit jedem geordneten Übergang wiederholt sich 128 Mal. Die 81.920
richtigen Fortsetzungen sind von 20 Grundgraphen mit je zwei
entgegengesetzten Zuordnungen abhängig. Das prüft Dauerbetrieb auf
dieser kleinen Aufgabe. Der nötige Kontext ist kurz.

## Was änderte sich?

Den Graphen mit 256 Zellen und fünf direkten Ein- und Ausgängen lernen
wir [wie bisher](direct-local-stability.md). Nur für den Betrieb nach
dem Training ändern wir die Koeffizienten der bereits bestehenden
[Schreibregel](direct-local-traces-protocol.md). Sie ist an den
Aktivitätsverlauf der Quelle gekoppelt. Eine lokale Freisetzung ermöglicht
eine Änderung, wenn die Änderung der Quellaktivität nach einem Anstieg
wieder abnimmt. Der Detektor verwendet Schwelle 0,00001, Spitzenwerterhalt
0,5 und Freisetzungsanteil 0,5. Es gibt keinen externen Schreibtakt.

Für die vorzeichenbehaftete Koaktivität e und die bisherige Spur s gilt
mit z = s / (0,001 + |s|) bei Freisetzung

    g = sigmoid(−0,5 + 12 |e| + m |z| + a e z)
    s' = begrenze(s + α · 0,225 e · g, −0,9, 0,9)

Bei m = −12 und a = −8 sinkt g bei gleichgerichteter Aktivität für
größere |s|. Bei Gegenrichtung ist g bei gleichem |e| und |s| größer.
Eine langsamere Zunahme liefert keine dauerhafte Schranke unterhalb von
0,9. Zwischen Freisetzungen bleibt s bestehen.

## Wiederholung und Auswahl

Die zusätzliche Beobachtung liefert exakt die [früheren Entscheidungen
und Ausgabewerte](direct-local-series.md) für 10.240 Aufgaben auf
15888 bis 15907. So viele Kontakte stehen am Grenzwert |s| = 0,9.

| Quelle und Verbindung | Nach 256 Aufgaben mit bisheriger Regel |
|---|---:|
| Eingang | 94,78 % |
| Rückwirkung der Ausgänge | 78,16 % |
| Innere erregende Zelle | 57,18 % |
| Innere hemmende Zelle | 61,63 % |
| Neu gebildet, erregend | 81,12 % |
| Neu gebildet, hemmend | 77,36 % |

Die Auswahl auf sechs anderen Graphen 15908 bis 15913 vergleicht 24
Einstellungen. Mit α = 0,026 und den beiden negativen Koeffizienten
ist der mittlere kleinste Abstand zum nächsten Ausgang mit 1,113125
etwas größer als bei α = 0,13 mit 1,113038. Die kleinere Stärke erfüllt
bei keinem der zwölf Modelle beide Aktivitätskriterien. Die gewählte
Stärke 0,13 erfüllt sie bei allen zwölf.

## Bestätigung auf 15914 bis 15933

| Einstellung α / m / a | Ganze Folgen / 10.240 | Letztes Viertel / 2.560 | Beide Zuordnungen fehlerfrei / 20 |
|---|---:|---:|---:|
| Bisher 0,65 / 9 / 8 | 2.230 | 316 | 0 |
| Nur geringere Stärke 0,13 / 9 / 8 | 5.978 | 641 | 0 |
| Nur Koeffizienten 0,65 / −12 / −8 | 10.240 | 2.560 | 20 |
| Auswahl 0,13 / −12 / −8 | 10.240 | 2.560 | 20 |
| Auswahl und Spuren nach jedem Tick löschen | 10.240 | 2.560 | 20 |

Die gewählte Variante gewinnt auf allen 20 Graphen gegen die bisherige
Regel. Die geänderten Koeffizienten allein reichen bei der kürzeren
Prüfung aus. Der Vergleich mit Löschen zeigt keinen zusätzlichen Nutzen
der Spuren für die Entscheidung. Der längere Lauf wurde gemäß Protokoll
nur mit der gewählten Variante durchgeführt.

Alle 40 Modelle haben bei Aufgabe 256 wenigstens eine Spur mit |s| ≥ 0,01
und wenigstens eine Änderung mit |Δ| ≥ 0,00001 zwischen Aufgaben 65 und 256.
Die größten Beträge im gesamten Netz am Ende von Aufgabe 256 und 2.048
sind 0,022110 und 0,024192. Bei den Eingängen erreichen am Ende 8,84 %
der Spuren 0,01. Während Aufgaben 1.025 bis 2.048 zählen wir dort
121.034 Änderungen ab 0,00001. Diese Zähler erfassen den vorgeschlagenen
Zuwachs vor der Begrenzung, auch bei sehr kleinen oder verschwindenden
Langzeitgewichten. Die Protokolle enthalten keine Schreibereignisse
aus den Diagnosezweigen zur bedingten Punktwahrscheinlichkeit.

## Reproduktion

[Ausgabewerte, Zustandsstatistiken und Prozessmessungen](direct-local-traces).
Die Auswertung prüft den alten Verlauf, die Aktivitätsbedingungen und
die Übereinstimmung der ersten 256 Aufgaben des langen Laufs einschließlich
aller Ausgabewerte. Summierte CPU-Zeiten für Wiederholung, Auswahl, kurze
und lange Prüfung 117,90 s, 69,87 s, 137,65 s und 150,80 s. Höchstes RSS
eines Prozesses 39.468 KiB. Der Start über Python kann das RSS beeinflussen.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
cargo test --locked --release --example neural_signal --features checkpoint -- local_pairing
python3 -B docs/benchmarks/tools/direct_local_traces.py
python3 -B docs/benchmarks/tools/direct_local_traces.py --collect /tmp/new-traces --jobs 4
~~~
