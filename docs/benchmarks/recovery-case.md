# Wenn die richtige Ziffer gewinnt und die Antwort trotzdem falsch ist

Auf die Frage `ECM|BDN?BD` soll NERVA den Wert der Kategorie von BD
ausgeben. EC hat M, BD hat N. In Welt 12 bedeutet N die Ziffer 2,
in Welt 21 bedeutet N die Ziffer 1. Die vollständige Antwort endet
jeweils mit einem Punkt. Die Frage enthält kein Kennzeichen der Welt.
Welche Bedeutung N hat, ergibt sich aus der früheren Übung.

Nach dem Lernen einer zweiten Aufgabe **scheitert dieselbe Frage in
beiden Welten aus verschiedenen Gründen**. In Welt 12 ist die Ziffer
richtig, doch als zweites Zeichen folgt noch eine 2. In Welt 21
gewinnt bereits die falsche Ziffer.

![Zeitlicher Abstand im Kern und Vorsprung von Ziffer und Punkt für die Frage nach BD in beiden Lernwelten](recovery/confirmation/path-18440.svg)

## Auswahl des Falls

Dies ist eine ergänzende Beschreibung eines bekannten Fehlers im
[ersten Bestätigungsblock](recovery/confirmation/). Für Start 18440
durchläuft das [Prüfprogramm](tools/recovery_path.py) die neuen Paare
in der Reihenfolge des Generators. Es nimmt die erste nach B verlorene
direkte Frage mit verschiedenen Kategorien in einer zuvor vollständig
gelösten Gruppe. Bei gleicher Frage kommt Welt 12 zuerst. Die Auswahl
hängt weder von der Art des Fehlers noch vom Erfolg einer späteren
Hilfe ab. Die Häufigkeit dieser Fehler lässt sich aus einem ausgewählten
Fall nicht ableiten.

## Zwei Namen und zwei Lernwelten

Die andere Frage `ECM|BDN?EC` ändert nur den Bezug. Beide Namen fehlen
in allen Übungslisten. Jede Tabellenzelle enthält die beiden tatsächlich
erzeugten Zeichen einschließlich eines etwaigen Fehlers. Die ersten
drei Zeilen bilden eine Folge. Die weiteren Übungen beginnen auf
getrennten Kopien nach B. Der letzte Zweig setzt die Zeile „Erneut A“
mit derselben B-Übung fort.

| Zustand | 12, EC soll `1.` | 12, BD soll `2.` | 21, EC soll `2.` | 21, BD soll `1.` |
|---|---|---|---|---|
| Vor dem Lernen | `MM` | `2M` | `MM` | `2M` |
| Nach A | `1.` | `2.` | `2.` | `1.` |
| Nach B | `1.` | `22` | `2.` | `2.` |
| Kurze A-Übung auf acht anderen Namen | `1.` | `2.` | `2.` | `1.` |
| Erneut A mit zurückgesetztem Optimierer | `1.` | `2.` | `1.` | `1.` |
| A mit fortgesetztem Optimierer und Phasenzähler | `1.` | `2.` | `2.` | `1.` |
| Nach erneutem A und danach wieder B | `2.` | `2.` | `2.` | `2.` |

Nach 12.288 Beispielen mit der alten Regel auf acht anderen Namen
gelingen alle vier Antworten wieder. Bei der vollständigen Wiederübung
mit 294.912 Beispielen greift Welt 21 für beide Namen zur 1. Nach einer
weiteren B-Übung erzeugen beide Welten für beide Fragen `2.`. Die
richtige Antwort für BD in Welt 12 ist dann mit einer konstanten
Antwort vereinbar. Für das Umschalten zwischen den Namen zählt das Paar.

## Weg vom Reiz zur Antwort

1. Die ersten acht Eingaben bis einschließlich `?` sind gleich. Das
   neunte Zeichen ist E oder B, das zehnte C oder D. Bei Takt 9 sind die
   32 Kernaktivitäten noch deckungsgleich. In Takt 10 werden die
   Unterschiede im Kern sichtbar. Darauf folgen zwei Takte ohne äußeren
   Reiz.
2. In Takt 12 entscheidet der größte von 23 unmaskierten Ausgangswerten
   über das erste Zeichen. Nach B in Welt 12 führt die 2 für BD mit
   1,332 Logitpunkten. In Welt 21 liegt die richtige 1 um 2,522 Punkte
   zurück. Der Abstand der beiden Fragezustände im Kern steigt in Welt
   21 von 0,492 nach A auf 0,830 nach B. Mehr Abstand kann mit einer
   schlechteren Auswahl einhergehen.
3. In Takt 13 erhält das Netz seine **eigene** erste Ausgabe. In Welt
   12 sinkt der Vorsprung des Punkts für BD von 11,977 nach A auf
   −1,512 nach B. In Welt 21 gewinnt der Punkt nach B mit 10,872 Punkten
   Vorsprung. Dort stimmt das Format trotz falscher Wahl.

Für beide Welten zeichnet das [Pfadarchiv](recovery/confirmation/path-18440.json.gz)
je Takt den Reiz, alle 78 Aktivitätswerte und die Summe der absoluten
Synapsenspuren auf. Hinzu kommen beide vollständigen Ausgangsvektoren,
die Kennungen gesperrter Kontakte und die Prüfsumme des Modells. Die
Abstände oben sind euklidische Abstände der 32 inneren Aktivitäten.
Der Vorsprung ist der Wert des Sollzeichens abzüglich des größten
Werts aller anderen Ports.

## Was ein Eingriff zeigt

Die nach [Vorabprotokoll][protocol] ausschließlich auf der Validierung
ausgewählte erste Zelle ist in beiden Welten Zelle 74. Bei Sperre ihrer
32 ausgehenden Kontakte nach A gibt Welt 12 auf beide Fragen `11` aus.
Bei der ersten Kontrollziehung mit Zelle 49 und 28 Kontakten entstehen
`11` und `22`. Beide Ziffern stimmen dabei, beide Punkte fehlen. In
Welt 21 entstehen bei Sperre von Zelle 74 die Antworten `12` und `22`.
Bei der Kontrolle mit Zelle 53 und 32 Kontakten bleiben die vollständigen
Antworten erhalten. Die Störmengen der ersten Welt sind unterschiedlich.

In Welt 12 führen unter anderem die Synapsen 1022, 1102 und 1060 von
Zelle 74 zu den Ausgängen für 1, 2 und den Punkt. Zwischen A und AB
ändert sich ihr Gewicht von 0,031 auf 0,063, von 0,024 auf 0,009 und
von 0,058 auf 0,050. Der Eingriff betrifft weitere Verbindungen.
Er isoliert deshalb weder einen einzelnen Kontakt noch eine Zelle,
in der die Regel gespeichert wäre.

Eine Pause von einem Takt vor der Frage liefert nach B in Welt 12
zweimal `2.`. Damit kommt der verlorene Fall BD zurück, während EC
verloren geht. Das Übertragen aller individuellen Gedächtniswerte aus
A stellt hier beide Antworten wieder her. In Welt 21 liefert dieselbe
Übertragung zweimal `2.`. Das Zurückkopieren alter Parameter bringt
Information aus dem früheren Modell ein. Seine Wirkung ist getrennt von
der Pause und der kurzen Wiederübung auszuweisen.

## Nachrechnen

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/recovery/confirmation
root=$(mktemp -d)
python3 -B "$tools/recovery_path.py" "$p" "$p/path-18440.json.gz"
python3 -B "$tools/recovery_path_figure.py" "$p/path-18440.json.gz" "$root/path.svg"
python3 -B "$tools/recovery_cases.py" "$p" 18440 12 retrieval AB memory --prompt 'ECM|BDN?BD'
~~~

Für die Grafik sind Matplotlib und ein beschreibbares Verzeichnis
`$root` erforderlich. Mit den [wieder erzeugten Modellen](recovery/confirmation/README.md)
vergleicht dieser Befehl auch die vollständigen Zeitreihen.

~~~sh
python3 -B "$tools/recovery_path.py" "$p" "$p/path-18440.json.gz" \
  --models "$samples" --binary "$instrument"
~~~

[protocol]: https://github.com/SirGator/NERVA/blob/cb08b836446dbd4e7de68e78c8d5e5dec7aa6064/docs/research/retention-protocol.md
