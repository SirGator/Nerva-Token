# Fortlaufende Farbaufgaben ohne Zurücksetzen

**640 von 640 Paaren** gelingen der gemeinsam gewählten Einstellung
ohne Neustart. Die frühere löst auf denselben Graphen drei Paare.
Das lokale Lernen sah nur einzelne Sätze. In jedem Test werden beide
Antworten und die folgenden Punkte tatsächlich erzeugt und wieder
als Eingabe verwendet. Es gibt weiterhin fünf direkte Ports pro Richtung.
Die vier Kombinationen von Farbe und Anweisung waren im Training bekannt.
Neu sind die Satzfolgen und die neuronalen Zustände beim zweiten Satz.

## Wahl der Dynamik

Die Wiederholung auf den 40 früheren Modellen ergibt dieselben
Ausgabewerte wie im [ersten fortlaufenden Test](direct-local-continuity.md).
In der zweiten Aufgabe liegen dort im Median 88,2 % der inneren Zellen
bei einem Betrag über 0,95. Auf sechs weiteren Graphen haben wir
[vor dem Lernen](direct-local-stability-protocol.md) nach einer
Parametergruppe gesucht, in der beide neuen Hinweise auch bei
verschiedenen Vorgeschichten gemeinsam wirken. Weder die Kontaktwahl
noch die lokale Lernregel kennt die richtigen Antworten.

| Parameter | Bisher | Gewählt |
|---|---:|---:|
| Anfangsfaktor der Eingangsverbindungen | 7 | 17 |
| Innere erregende Quellen | 7 | 1 |
| Innere hemmende Quellen | 17 | 17 |
| Rückwirkung der Ausgabeneuronen | 7 | 1 |
| Ticks pro Wort | 6 | 4 |

Alle Faktoren multiplizieren dieselben vorhandenen positiven
Gewichtsbeträge. Alle Vorzeichen, Portidentitäten und möglichen
Verbindungen bleiben erhalten. Die Ausgänge bilden ihre eingehenden
Kontakte weiterhin [alle 32 Durchgänge](direct-local-maturation.md)
anhand der [lokalen Evidenz](direct-local-release.md). Pro Modell
1.024 Durchgänge, jeweils vier Sätze zu vier Wörtern. Damit sind es
65.536 statt 98.304 Ticks vor der Prüfung.

## Prüfung auf 15868 bis 15887

Mediane nach dem Lernen auf den 40 Modellen. M₀ und M₁ messen die
gemischte Komponente beider Hinweise in den übertragenen Signalen aller
246 inneren Zellen ab Ruhe bzw. nach Mittelung über die vier vorgegebenen
Vorgeschichten. H ist die Abweichung zur jeweiligen Antwort ab Ruhe.
Der Anteil nahe der Aktivitätsgrenze bezieht sich auf die zweite Aufgabe.

| Variante | M₀ | M₁ | H | Anteil über 0,95 | Paare ab Ruhe / 640 | Ohne Neustart / 640 |
|---|---:|---:|---:|---:|---:|---:|
| Bisher | 0,01297 | 0,00153 | 0,28722 | 81,59 % | 612 | 3 |
| Nur schwächere Rückwirkung | 0,01441 | 0,00139 | 0,30517 | 80,17 % | 602 | 2 |
| Gewählt | 0,01296 | 0,01309 | 0,00376 | 0 % | 640 | 640 |

Die Rückwirkung allein zu verringern erklärt die Verbesserung nicht.
In der gewählten Variante ist der Faktor der inneren erregenden
Quellen bereits eins. Die vorgesehene Kontrolle mit Faktor eins für
die Ausgabe fällt damit zusammen. Der Vergleich ändert mehrere Größen
gemeinsam. Ihre Einzelbeiträge bleiben zu klären.

Die gewählte Variante löst alle 160 Wiederholungen und 480 Wechsel.
Jeder der 20 Graphen gewinnt gegen die bisherige Einstellung.
Ein, sechs, 24 oder 96 Ticks ohne Reiz **zwischen** den Aufgaben
erhalten dieses Ergebnis. Auch ohne Schreiben der kurzfristigen Spuren
während des Tests gelingen alle Paare. Die jeweils zwei eng benachbarten
Hinweise reichen aus. Eine lange Pause **zwischen** den beiden
Hinweisen oder eine längere freie Folge wurde hier nicht geprüft.

## Reproduktion

[Auswahl, Quellen und Ausgaben](direct-local-stability). 18,62
CPU-Sekunden für die 252 Einstellungen auf sechs Graphen,
0,25 für unabhängiges Nachrechnen der gewählten und der bisherigen
Einstellung, 204,36 für den Nachlauf und 474,05 für die frische
Prüfung. Höchster RSS je Prozess 23.304 KiB. Der Prüfer verwendet
NumPy, prüft zusätzlich die gespeicherten alten Ausgaben und liest
die 246 Rohwerte aus der letzten Spalte der Zeilen before und after.
Der Wert 4 bei first bezeichnet die Messung ab Ruhe.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_stability.py
python3 -B docs/benchmarks/tools/direct_local_stability.py --collect /tmp/new-local-stability
~~~
