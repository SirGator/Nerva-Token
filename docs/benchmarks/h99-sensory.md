# H99 · Welche Rückkopplung erreicht den Rest des Netzes?

[H99](h99-protocol.md) prüft, wie stark die Verbwahl davon abhängt,
dass ausgelesene Zellen ihre Aktivität an andere Netzbereiche senden.
NERVA Sensory trennt diese interne Rückmeldung von der Rückmeldung
über eine tatsächlich ausgeführte Aktion.

## Zwei Rückwege in Sensory

Im [kortikalen Standardmodell][config] erzeugt ein Bild sensorische
Raten. Beim [Aufbau des Graphen][topology] versorgt jeder visuelle Sensor
bis zu vier nahe Kernzellen. Jede Kernzelle sendet an bis zu vier
andere nahe Kernzellen. Bis zu acht erregende Kernzellen treiben
pro Taste eine Motorzelle an. Diese drei Kantengruppen sind plastisch.

Mit `feedback` erhalten je Taste bis zu drei Kernzellen jeweils zwei
feste Eingänge mit 1,5 ms Verzögerung.

| Quelle | Gewicht ab Werk | Auslöser |
|---|---:|---|
| Motorzelle | 0,35 | Eigener motorischer Impuls |
| Separate Aktionskopie | 0,9 | [Vom Host bestätigte Taste][keys] als [Eingabe beim nächsten Bild][frame] |

Der gemeinsame Schalter unterbricht beide Wege. Das Modell [zählt
ihre Ankünfte getrennt][arrivals]. Der [Tastendecoder][decoder] zählt
Impulse im Zeitfenster und wählt unter den zugelassenen gewöhnlichen
Tasten höchstens einen Gewinner. Bei Gleichstand enthält er sich
standardmäßig. Modifikatortasten haben eigene Kanäle.

[Pair-STDP][stdp] nutzt präsynaptische Ankünfte und postsynaptische
Impulse. Bei [automatischer Wahl][learning] aktivieren Neuromodulation
oder die hippocampale Architektur die Dreifaktorregel. Für die
Auswertung zählt die resultierende Wahl. In einem separaten
[Vier-Tasten-Versuch][opponent] verzögerte die Hemmung bei 144 von
144 Ankünften den Rückweg. Nur 1 von 48 Paaren gelang in beiden
Richtungen.

## Was der Tokenversuch übernimmt

Schon vor H99 senden die 250 Auslesezellen im [Fast-Ring][ring] ihre
Aktivität weiter. [Beobachten][observe] liest lediglich den Zustand.
Fast berechnet vier Ticks je Token. Der [Sprachverlust][train]
liefert Gradienten für Einbettungen, Kanten und Zellparameter.
Beim [Test mit vorgegebenem Präfix][score] beginnt jede
Geschichte mit zurückgesetztem Zustand und leeren Spuren. Nur bei der
[freien Fortsetzung](../../examples/graph_outputs.rs) wird das gewählte
Token zur nächsten Eingabe.

Der [H94-Korpus](h94-corpus.md) und die [Paarbildung aus H97](h97-pair-order.md)
bleiben erhalten. [H95](h95.md) fand auslesbare Tierinformation, während
[H96](h96-reference.md) beim regulären Fast-Kopf 0 von 96 vollständigen
Testpaaren meldete. [H98](h98.md) zeigte die Empfindlichkeit gegenüber
Kopf und Lernrate. Deshalb zählen in H99 beide Entscheidungen über
alle 135 Tokens sowie separat Verbverlust und Gesamtverlust.

## Welche Kanten der Eingriff trifft

Die [Auswahl](../../src/model/graph_output.rs) nimmt Zellen mit Index
`floor(i × 250 / m)` für `i = 0 … m−1` in die Gruppe O auf.
R enthält alle anderen Zellen einschließlich der übrigen Auslesezellen.
Die folgenden Zahlen sind aus den 16.000 gerichteten Ringkanten berechnet.
Die Schichten mit Breiten 251, 250, 249 und 250 stehen zeilenweise in
der Reihenfolge 0, 3, 1, 2. Fehlende Einträge entfallen. Jede Zelle
sendet an die nächsten 16 Positionen.

| Arm | Zellen in O | O → R | Empfänger in R | O → O |
|---|---:|---:|---:|---:|
| B | 135 | 1.890 | 865 | 270 |
| C | 32 | 512 | 512 | 0 |

**C besitzt im 1.000er-Ring keine direkten Kanten innerhalb von O.**
Zellgedächtnis und Eingänge aus R bleiben erhalten. Ein Umlauf über
Kanten zur selben Zelle benötigt mindestens 63 Ticks. Vom ersten
Tiertick bis zur Verbvorhersage bleiben nur 35 weitere Ticks.
In dieser Zeit kann ein Signal über R andere Ausgabezellen erreichen.

- **Nach dem Training** setzt eine Kopie von B bzw. C ausschließlich
  O → R auf Gewicht null und unplastisch. Die [Spur wirkt multiplikativ][trace].
  Kanten-IDs, Kalibrierung, Decoder, R → O und O → O bleiben erhalten.
  Der Vergleich der 32 Testpaare je Seed misst die unmittelbare
  Abhängigkeit der gelernten Lösung. Bei null gelösten Paaren kann
  diese Trefferzahl keinen weiteren Verlust zeigen.
- **Ab Trainingsbeginn** blockieren B0 und C0 dieselben Kanten.
  Der Unterschied schließt die Anpassung der übrigen Parameter und
  die geringere Zahl trainierbarer Gewichte ein.

## Weiterführende Kontrollen außerhalb von H99

Eine Scheinkontrolle könnte je Empfänger in R gleich viele erregende
Eingänge aus Schicht 1 nach aufsteigender Kanten-ID blockieren.
Das passt Ziel und Anzahl an, lässt die Signalstärke aber offen.
Für eine inhaltliche Kontrolle könnte man je Tick die tatsächlich
übertragenen Beiträge auf O → R aufzeichnen. Zuerst müsste die eigene
Wiedergabe das Ergebnis exakt reproduzieren. Dann ließen sich die
Beiträge innerhalb jedes Geschichtenpaars tauschen. Bis zur Verbwahl
unterscheiden sich die Präfixe ausschließlich beim Tier.

[config]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/config.rs#L95-L122
[topology]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/topology.rs#L241-L369
[keys]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1300-L1320
[frame]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1638-L1654
[arrivals]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1794-L1806
[decoder]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/nerva-qemu/src/motor_decoder.rs#L170-L251
[stdp]: https://github.com/SirGator/NERVA/blob/ff9e408cc915f38a9aa2b95cb12b9c9c6f2b3c9e/src/learning/pair_stdp.rs#L797-L900
[learning]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L429-L457
[opponent]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/research/action_effect/affordance_opponent_probe/README.md#L1-L23
[ring]: https://github.com/SirGator/Nerva-Token/blob/6eb5746e3ce5d80db258cbc1607f0da2d66d272e/src/model.rs#L627-L683
[observe]: https://github.com/SirGator/Nerva-Token/blob/6eb5746e3ce5d80db258cbc1607f0da2d66d272e/src/model/event_stream.rs#L224-L234
[train]: https://github.com/SirGator/Nerva-Token/blob/6eb5746e3ce5d80db258cbc1607f0da2d66d272e/src/model/fast_training/language.rs#L195-L234
[score]: https://github.com/SirGator/Nerva-Token/blob/6eb5746e3ce5d80db258cbc1607f0da2d66d272e/src/model/fast_training/language.rs#L265-L299
[trace]: https://github.com/SirGator/NERVA/blob/e12bd0c0f0bd710435e0f4f2c3d8133e4f073889/src/runtime/iterative/execution.rs#L1553-L1577
