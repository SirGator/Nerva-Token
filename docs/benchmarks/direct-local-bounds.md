# Lokale Schreibregel und numerische Empfindlichkeit

Auf 20 neuen Graphen hat eine veränderte Rückwirkung der synaptischen
Spur die größte beobachtete Differenz zwischen CPU und CUDA von 0,10108
auf 0,00005639 gesenkt. Beide Einstellungen erzeugten auf beiden Geräten
jede Antwort richtig. Die kleinste Reserve der richtigen Farbe sank.
Die Aufgabe umfasst vier bekannte Eingaben und fünf Wörter oder Zeichen.
Sie misst Stabilität bei vielen Wiederholungen mit zwei direkt benachbarten
Hinweisen. Der Nutzen der Spuren für das Lösen dieser Aufgabe bleibt offen.

## Eingriff an der einzelnen Synapse

Die [vorherige Diagnose](direct-local-drift.md) zeigte bereits vor dem
ersten abweichenden Freisetzungszeitpunkt wachsende Unterschiede. Die
[Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/78b5af5/docs/trace-stability.md)
betrifft den Zuwachs bei fester vorzeichenbehafteter Koaktivität e.

    z(s) = s / (0,001 + |s|)
    s' = begrenze(s + 0,225 α e sigmoid(−0,5 + g |e| + m |z(s)| − k e z(s)), −0,9, 0,9)

* Das bisherige Profil `damped` mit α = 0,13, g = 12, m = −12 und k = 8
  vergrößert den Abstand verschiedener nichtpositiver Spuren bei gleichem
  positiven e bis 1.
* Das ausgewählte Profil `signed` mit α = 0,002, g = 12, m = 0 und k = 16
  kann den Abstand bei identischer Reizfolge mit |e| ≤ 1 erhalten oder
  verkleinern. Bei verschiedenen Folgen ist der zusätzliche Abstand
  durch 0,0036 mal die Summe absoluter Reizunterschiede beschränkt.

Das gilt für einen Kontakt über reellen Zahlen. Die Eingänge können ihrerseits
von vorherigen Zuständen abhängen. Die Abschätzung beinhaltet keine Garantie
für das rekurrente Netz oder für identische Entscheidungen in FP32.
Mehrere Koeffizienten wechseln zusammen. Der Versuch isoliert daher
keinen einzelnen Koeffizienten als Ursache.

## Auswahl und Prüfung

Das [Protokoll](direct-local-bounds-protocol.md) legt die Auswahl vorab
fest. Gleiche lokale Entwicklung mit je 1.024 Epochen, ein fester
Eingang und Ausgang pro Token, 246 innere Zellen, vier Ticks je Wort.
Die neuen Koeffizienten gelten im Betrieb. Auf den sechs
Entwicklungsgraphen 15954 bis 15959 unter beiden Zuordnungen bestehen
10 von 24 Varianten die Aktivitätsprüfung nach 256 Aufgaben. Alle zehn
lösen je 24.576 von 24.576 Aufgaben bei Verlängerung auf 2.048 pro Modell.
Der mittlere kleinste Abstand der richtigen Farbe entscheidet knapp
für g = 12 und k = 16 mit 1,22268 gegenüber 1,22147 für g = 4 und k = 10.
Daraus folgt keine gesicherte Überlegenheit gegenüber dieser Alternative.

Auf den neuen Graphen 15960 bis 15979 lernen jeweils zwei Modelle
entgegengesetzte Zuordnungen für dieselben Anweisungen. Eine Sitzung
umfasst 8.192 zufällig angeordnete Aufgaben und 32.768 fortlaufende
Tokens. Nach jedem Hinweis-Paar erzeugt jedes Gerät Farbe und Punkt frei
mit der größten Ausgabeaktivität. Beide eigenen Ausgaben wirken zurück.
Wir messen die größte absolute Abweichung über alle fünf Ausgänge bei
beiden Entscheidungen und verwenden pro Graph das Maximum beider Zuordnungen.

| Prüfung | damped | signed |
|---|---:|---:|
| Korrekte Antwortpaare je Gerät | 327.680/327.680 | 327.680/327.680 |
| Graphen mit beiden Zuordnungen fehlerfrei auf beiden Geräten | 20/20 | 20/20 |
| Aktive Modelle nach 256 Aufgaben | 40/40 | 40/40 |
| Median der maximalen Logitabweichung je Graph | 0,019274 | 0,000003099 |
| Größte Logitabweichung | 0,101076 | 0,000056386 |
| Kleinster Vorsprung der richtigen Farbe auf CPU | 0,400144 | 0,185348 |
| Kontakte mit Spur ab Betrag 0,01 am Ende aller Sitzungen | 9.154 | 79.821 |
| Größter Spurbetrag am Ende | 0,03648 | 0,50109 |
| Schreibversuche ab Betrag 0,00001 in den letzten je 256 Aufgaben | 1.046.067 | 9.315.308 |

Auf allen 20 Graphen sinkt die maximale Abweichung mindestens um den
Faktor zehn und bleibt unter 0,001. Das erfüllt beide Kriterien
(14 bzw. 16 Graphen). Kein Modell erreicht am Ende die Spurgrenze.
Eine geringere einzelne Schreibstärke ergibt hier zusammen mit der
geänderten Rückwirkung mehr große Spuren. Die Zahl der unabhängigen
Graphen ist 20. Die vielen Antworten innerhalb einer Sitzung sind abhängig.

## Reproduktion

Die [Messdateien](direct-local-bounds) enthalten alle freien Tokenwahlen,
die Ausgaben am jeweils kleinsten Farbvorsprung und am größten
Geräteunterschied je Abschnitt sowie Statistiken der Spuren. Die Prüfung
rekonstruiert die ausgewiesenen Differenzen der gespeicherten FP32-Werte
exakt. Zur unabhängigen Suche nach den Extrema über sämtliche
Zwischenschritte ist eine Neumessung erforderlich.

| Stufe | Prozesse | CPU-Sekunden zusammen | höchster RSS eines Prozesses in KiB |
|---|---:|---:|---:|
| 256 Aufgaben | 12 | 67,050 | 19.268 |
| Verlängerung | 12 | 146,417 | 21.756 |
| Prüfung mit CUDA | 40 | 900,369 | 266.772 |

Die CUDA-Sitzung meldet 108.784 Byte für ihre eigenen Gerätefelder.
Treiber, Compiler und weitere Ressourcen sind darin nicht enthalten.
Zwei Prüfprozesse teilten sich die RTX 3060. Die Prozesszeiten enthalten
Training, beide Profile und Protokollierung. Sie ergeben keinen isolierten
GPU-Durchsatz.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint,cuda
python3 -B docs/benchmarks/tools/direct_local_bounds.py
python3 -B docs/benchmarks/tools/direct_local_bounds.py --collect /tmp/new-bounds --jobs 6 --device-jobs 2
~~~

Für die [direkte Texteingabe](direct-local-live.md) kann man das
gespeicherte Modell mit dem ausdrücklich angegebenen Profil `signed`
starten. Die früheren Profile bleiben verfügbar.

~~~sh
bin=target/release/examples/neural_signal
dir=$(mktemp -d)
"$bin" --local-pairing switch export-stream 15934 0 "$dir/model"
printf 'weiß anders\nschwarz gleich\nweiß gleich\n' |
    "$bin" --stream-words "$dir/model/local.nvt" signed 2
~~~
