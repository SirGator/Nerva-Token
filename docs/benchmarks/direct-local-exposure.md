# Die Satzgeschichte verändert vor allem die Rangfolge

Ein Vorzeichenwechsel ist [mathematisch möglich](https://github.com/SirGator/NERVA_Math/blob/cd0a5a5/docs/exposure.md),
in den tatsächlich gewachsenen Kontakten aber selten. Von 6.720
Gewinnern verfehlen bei getrennter Zentrierung der Antwortdifferenz
nur **zwei** die Schwelle. In **1.322 Fällen** gewinnt dagegen eine
andere Quelle auf denselben Beobachtungen. Die beiden Fälle mit
geändertem Vorzeichen sind in diesen 1.322 enthalten.

[Versuch und Kriterien](direct-local-exposure-protocol.md).
Zehn neue Grundgraphen mit je zwei Tier-Verb-Zuordnungen. Durchgehend
24 Sätze mit drei Lernbeobachtungen je Satz. Die [regionale Auswahl](direct-local-flow.md)
fiel auf das bisherige Profil. Daher läuft nur ein Modell je
Grundgraph und Zuordnung. Die tatsächlich gewachsene Schaltung und
ihre Lernregel bleiben in diesem Versuch unverändert.

## Was ändert sich an der Quellwahl?

Für jede Gelegenheit zur Kontaktbildung vergleichen wir sämtliche
noch freien Quellen des jeweiligen Empfängers. Die normale Wahl benutzt
einen gemeinsamen Mittelwert. In der Gegenrechnung bekommt der erste
Satz einen eigenen Mittelwert. Der 13. Satz dient als größenidentische
Kontrolle. Wir rechnen die Fälle einzeln auf der jeweils echten
Vorgeschichte nach. Eine hypothetische Änderung fließt nicht in die
nächste Epoche ein.

| Getrennt betrachteter Satz | Ursprüngliche Gewinner | Schwelle verfehlt | Andere Quelle mit getrennter Kovarianz | Andere Quelle bei zusätzlich getrennter Varianz |
|---|---:|---:|---:|---:|
| Erster, E | 5.372 | 0 | 513 | 1.018 |
| Erster, I | 1.348 | 2 | 809 | 835 |
| Dreizehnter, E | 5.372 | 0 | 680 | 717 |
| Dreizehnter, I | 1.348 | 0 | 263 | 270 |

Die beiden Ausnahmen betreffen denselben Grundgraphen 16173, Epoche
60 und Empfänger 40, je einmal pro Wörterbuch. In beiden Fällen
wechselt das Vorzeichen. In keinem Fall zeigen beide Gruppen für sich
ein zum gemeinsamen Wert entgegengesetztes Vorzeichen. Immer bleibt
mindestens ein Kandidat zulässig. Die geforderten 5 % Verlust der
Zulassung und sieben positiven Grundgraphen werden mit 0,03 % und
einem Grundgraphen deutlich verfehlt.

Unter den hemmenden Gewinnern ändert sich die Identität in 60,01 %
beim ersten und in 19,51 % beim 13. Satz. Das ist zunächst ein
beobachteter Unterschied zwischen den zwei Aufteilungen. Eine andere
Quelle kann auch dasselbe Signal liefern oder die Leistung senken.
Die Folge für die spätere Wortwahl muss mit neuem Lernen geprüft werden.

## Reproduktion

Die [kompakte Messreihe](direct-local-exposure) enthält für jeden
Gewinner beide Momentzerlegungen, die zwei Gegenentscheidungen samt
Höchstwerten und die Zahl verfügbarer Quellen. Der Prüfer berechnet
die gepoolten Momente und die Zulassung aus den Gruppenmomenten nach.
Beim Neulauf bleiben zusätzlich die exakten FP32-Werte aller Kandidaten
unter `raw`. Die Reduktion mit NumPy rekonstruiert alle 6.720 realen
Entscheidungen unabhängig von der Rust-Auswahl. Sie bricht bei
Abweichungen ab. Im Archiv steht nur die kompakte Auswertung.
20 Trainingsprozesse einschließlich Protokollierung mit zusammen
55,914 CPU-Sekunden und maximal 48.488 KiB RSS je Prozess.
Die zusätzliche Python-Auswertung ist darin nicht enthalten.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_exposure.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/benchmarks/tools/direct_local_exposure.py --collect /tmp/new-exposure
~~~
