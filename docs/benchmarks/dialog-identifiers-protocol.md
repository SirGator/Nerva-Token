# Können zwei bekannte Buchstaben einen neuen Namen bilden?

In den [bisherigen Aufgaben](dialog-wording.md) hatten viele
Bestandteile neuer Namen im Training nie eine positive Zielentscheidung.
Dieser Versuch stellt alle Kleinbuchstaben als Ziele bereit. Die beiden
Graphen erhalten dieselben 258 festen Ports pro Richtung einschließlich
Antwortmarke und Stopp. Wir verwenden Bytes ohne Verschmelzungen, damit
jeder Name in Frage und Antwort aus denselben Buchstaben besteht.

## Vorab festgelegter Vergleich

Wir ersetzen im Trainingssatz `crossed` in 672 Zeilen den Namen durch
einzelne bisher fehlende Buchstaben. In 2.688 weiteren Zeilen übt `twin`
je zwei gleiche Buchstaben, `pair` je zwei verschiedene in beiden
Reihenfolgen. Die Platzierung im Satz und die Länge jeder Frage und jeder
Antwort bleiben gleich. Die Häufigkeiten jedes Bytes stimmen über den
gesamten Trainingssatz für Eingabe und Ausgabe getrennt überein. Die Zahl
verschiedener Namen, Wiederholungen und die Korrelation zwischen den
beiden Buchstaben variieren gemeinsam.

Der Startgraph 16464 erhält je 8.064 Beispiele über 18 Epochen, 4.536
Updates, 12.931.128 Übergänge und 1.181.628 Zielentscheidungen.
Netzwerk, Lernrate und Mechanismen entsprechen `crossed` mit drei
Schritten je Byte. Der Vergleich mit früheren Modellen ist wegen der
anderen Segmentierung und Graphgröße beschreibend.

Wir reservieren 32 ungeordnete Buchstabenpaare für acht Python-Operationen.
Jede der 256 Aufgaben wird mit beiden Buchstabenfolgen gestellt. Nur wenn
beide frei erzeugten Ausdrücke einschließlich Stopp den syntaktischen Test
bestehen und alle Felder stimmen, zählt ein Erfolg. Ein erster Hinweis
auf Übertragung erfordert **mindestens 26 weitere vollständige Paare**
für `pair` gegenüber `twin` und mindestens 160 von 256 richtigen
Ausdrücken im bisherigen Test `combination`. Zusätzlich berichten wir
beide Namen, Umkehrungen, identische Ausgaben und die bisherigen sechs
Gruppen mit je 256 Aufgaben. Die früheren Formulierungen dieser Gruppen
wurden bereits zur Entwicklung genutzt. Der Versuch mit einem Startgraphen
kann keine allgemeine Überlegenheit belegen.

~~~sh
for v in twin pair
do
  python3 -B docs/benchmarks/tools/dialog_identifier_runs.py "/tmp/$v.json.gz" \
    --train "/tmp/letters-$v" --variant "$v" --device 0
done
~~~
