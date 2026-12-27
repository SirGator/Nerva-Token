# H99 · Skalierungsproben für drei Ausgaben

Alle drei Varianten führen einen kompletten Fast-Trainingsschritt
mit einer Million Zellen aus. In einer weiteren Größenprobe erzeugen
sie bei derselben Zellzahl je Vorhersage 32.768 gültige Logits. Die Daten stammen aus
einzelnen CPU-Läufen je Variante. [Messwerte](h99-scale.tsv) ·
[Programm](../../examples/graph_output_scale.rs)

## Ein konkreter Schritt bei einer Million Zellen

Jeder Graph hat vier Millionen gerichtete Kanten. 64 Eingabezellen
und 64, 135 beziehungsweise 32 Auslesezellen sind im Framework-Graphen
verteilt. Wir benutzen den Importpfad von NERVA Token, dieselbe
Fast-Regel und eine Folge aus drei synthetischen Token-IDs für
zwei reguläre Vorhersagen. Die Matrix bei B ist eine feste
Identität. Bei C ist sie ein festes Codebuch, bei A wird sie
mittrainiert.

| Arm | Auslesezellen | Zeit für zwei Vorhersagen | Gemeinsamer Trainingsschritt | Prozessspitze |
|---|---:|---:|---:|---:|
| A | 64 | 0,465 s | 3,504 s | 7,14 GiB |
| B | 135 | 0,473 s | 3,459 s | 7,14 GiB |
| C | 32 | 0,351 s | 2,655 s | 7,14 GiB |

Die Prozessspitze umfasst Aufbau, Kalibrierung, Vorhersage und
einen Update. Die Messung liegt auf einem Ryzen 9 7900X und
lief parallel zu weiteren Trainingsversuchen. Unterschiede der
Wandzeiten aus je einem Lauf sind deskriptiv. Dieser Graph
verwendet ein Viertel der Kanten des [H94-Millionenlaufs](h94.md)
und schmalere Ein- und Ausgaben.

## Ein großes Vokabular

Alle drei Varianten werten bei 65.536 Zellen, 262.144 Kanten
und 32.768 Token-IDs zwei vollständige Vorhersagen aus.
Auf dieser Stufe wird die Inferenz inklusive vollständigem
Wortschatz gemessen.

| Arm | Auslesezellen | Dichte Ausgabematrix samt Bias | Zeit für zwei Vorhersagen | Prozessspitze |
|---|---:|---:|---:|---:|
| A | 64 | 8,125 MiB | 0,019 s | 454 MiB |
| B | 32.768 | 4.096,125 MiB | 1,807 s | 4.681 MiB |
| C | 32 | 4,125 MiB | 0,018 s | 449 MiB |

Bei einer Million Zellen und 32.768 Token-IDs gibt es dieselben
Decodergrößen. Für zwei Vorhersagen ergeben sich folgende
Messwerte.

| Arm | Zeit für zwei Vorhersagen | Prozessspitze |
|---|---:|---:|
| A | 0,282 s | 6,48 GiB |
| B | 2,015 s | 10,61 GiB |
| C | 0,272 s | 6,48 GiB |

B speichert im Pilot die Einheitsmatrix dicht. Für diese direkte
Beobachtung genügt mathematisch ein indexierter Zugriff mit
linearer Kostensteigerung. Dieser spezielle Zugriff ist im
gemessenen Pfad noch nicht umgesetzt. C verwendet 32 zugeordnete
Ausgabezellen und eine kleinere Decodermatrix. Die Ausgabe berechnet
weiterhin einen Score je Token. Daraus folgt noch kein
Qualitätsvorteil des verteilten Musters.

Der Trainingsschritt verwendet 135 Token-IDs. Bei 32.768
Token-IDs messen wir den Aufbau und die Inferenz.

~~~bash
bash docs/benchmarks/tools/h99_scale_reproduce.sh
~~~

Der Vergleich lässt Wandzeiten und Prozessspitzen aus dem
Bytevergleich aus.
