# Die erregenden Ausgangspartner helfen auch bei durchgehend positiver Übertragung

Auf vier Büchern erreicht das direkte Modell mit lokal gewählten
Partnern **3,256081 Nats pro Token** und **19,14 %** richtige nächste
Tokens. Bei zufälligen Quellen mit denselben Vorzeichen, Zielen und
Geburtszeiten sind es 3,288965 Nats und 18,77 %. Mit einer erst beim
gemeinsamen Lernen aktivierten [Schwelle](direct-local-cutoff.md)
lag der Verlust bei 3,256166. Der Unterschied durch die frühere
Aktivierung bleibt mit 0,000085 Nats weit unter der [festgesetzten
Grenze](direct-local-positive-protocol.md) von 0,005.

## Was ändert sich an der Partnerwahl?

Bei 526 Neuronen sind 135 Eingänge und 135 Ausgänge fest einzelnen
Tokens zugeordnet. Die Übertragung positiver Aktivität gilt jetzt
auch in den ersten 80 lokalen Lernfenstern. Danach gehen nur die
gewählten Verbindungen in die nächste Phase ein. Ihre Beträge
und die Ausgangsversätze beginnen das gemeinsame Lernen bei null.
Die Wahl der Partner entsteht während des lokalen Lernens mit
Zielinformation. Anders als bei der unüberwachten Schaltung im
[neutralen Versuch](https://github.com/SirGator/NERVA/blob/5a2065f/docs/research/local-recruitment.md)
ist die richtige Fortsetzung hier Teil des Trainings.

Jeder der acht Graphen bildet 10.691 Kontakte aus dem inneren Netz zu
den Tokenausgängen. Von den insgesamt 85.528 Verbindungen behalten
85.163 dieselbe Quelle und dasselbe Ziel wie mit der früheren Regel.
77.803 sind erregend, 7.725 hemmend. Alle 1.080 Ausgabeneuronen
erhalten Zuflüsse, 1.012 von beiden Vorzeichen. Beim gekreuzten
Austausch ändern sich tatsächlich 77.419 erregende und 7.577
hemmende Quellen.

## Wie viel erklärt die Wahl eines Vorzeichens?

| Ausbildung der Ausgabe | NLL | Top 1 | NLL ohne kurzfristiges Schreiben im Test |
|---|---:|---:|---:|
| Beide lokal | 3,256081 | 19,14 % | 3,256000 |
| Nur E lokal | 3,259209 | 19,06 % | 3,259091 |
| Nur I lokal | 3,289285 | 18,79 % | 3,289157 |
| Beide zufällig | 3,288965 | 18,77 % | 3,288850 |
| Feste Partner, späterer Nullstart | 3,295314 | 18,57 % | 3,295272 |
| Feste Partner, Nullstart | 3,281314 | 18,82 % | 3,281211 |
| Feste Partner, ursprüngliche Gewichte | 3,291370 | 18,27 % | 3,291365 |

Der über die andere Wahl gemittelte Gewinn durch lokale erregende
Partner beträgt **0,031480 Nats** mit gleichem Vorzeichen auf
allen Graphen und Büchern. Der I-Beitrag von 0,001403 und die
Wechselwirkung von 0,003448 verfehlen die Grenze. Der Vergleich
berücksichtigt die sehr unterschiedliche Zahl von Kontakten je
Vorzeichen. Er betrifft die Quellenwahl vor gemeinsamem Lernen,
die Bedeutung der Kontakte im fertigen Modell ist eine eigene Frage.

Gegenüber beiden festen Startvarianten und der zufälligen Paarung
gewinnt die lokale Variante jeweils mehr als die geforderten 0,02
Nats. Allerdings ist auch ein einfaches Trigramm auf denselben
Büchern mit 2,921505 Nats und 24,98 % Treffern deutlich besser.
Die Bücher sind aus früheren Vergleichen bekannt.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/direct_local_positive.py
python3 -B docs/benchmarks/tools/direct_local_positive.py --export-dir NEU --books BUECHER --jobs 4
~~~

Die [Messungen](direct-local-positive/) umfassen pro Graph und
Bedingung 45.056 Prüfziele aus pg1497, pg3207, pg1232 und pg5827.
Das Training umfasst 360.448 Ziele, davon bei lokaler Bildung 28.160
für die Quellenwahl, beim späteren festen Start entfallen diese.
Die acht CPU-Läufe für die Wahl benötigten summiert 146,59 s bei
höchstens 50.624 KiB RSS. Die Wiederholung der ursprünglichen Wahl
auf 16418 benötigte weitere 20,95 s und reproduzierte die Datei
bytegenau. Über 56 GPU-Prozesse fielen 2.166,44 s Laufzeit bei
höchstens 292.484 KiB RSS und beobachteten 234 MiB GPU-Speicher pro
Prozess an. Das Abtasten alle 500 ms kann Spitzen übersehen.

Der [Anschlussversuch](direct-local-interaction.md) trennt den
Beitrag jedes einzelnen Reizes vom Beitrag ihrer Kombination.

Bei [gleicher Verdrahtung](direct-local-response.md) lässt sich
der Effekt der Signalstärke nach der Kontaktbildung isolieren.
