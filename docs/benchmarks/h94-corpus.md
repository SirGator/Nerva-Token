# H94 · Wortfolgen und Trainingspfade

## Kontrollierter deutscher Korpus

Der [Generator](../../examples/fast_language/corpus.rs) kombiniert
eigene deutsche Satzvorlagen. Er benötigt keine Downloads. Eine der
Testfolgen lautet

> Am Gatter wartet Jan geduldig. Daneben steht ein Frosch. Ein Blatt
> fällt ins Gras. Dann quakt er.

Jede Folge umfasst 23 Tokens einschließlich Start, Ende und einzeln
gezählter Satzzeichen. Das sind 22 Vorhersagen des jeweils nächsten
Tokens. Der Wortschatz von 135 Einträgen ergibt sich aus der Grammatik.
Die Startmarke hat ID 0, das Ende ID 1. Die übrigen Einträge sind
lexikografisch sortiert. Alle 135 kommen im Trainingssplit mit 256
Folgen vor.

Der Generator kombiniert acht Einstiege, acht Namen, vier Sätze zur
Einführung des Tiers, acht Tiere, 16 Zwischensätze und vier Einleitungen
des letzten Satzes. Bei nullbasierter Zählung mit Startmarke steht
das Tier an Position 10 und sein Verb an Position 19. Dazwischen liegen
acht Tokens. Für je zwei benachbarte Varianten einer Geschichte ändern
sich ausschließlich das Tier und das Verb. Je acht aufeinanderfolgende
Beispiele ab einer Achtergrenze enthalten jedes Tier genau einmal.

Die Aufteilung hängt nur von den nullbasierten Indizes von Einstieg
$i$, Name $j$ und Zwischensatz $k$ ab. Die Kombination bleibt mit allen
ihren Varianten in genau einer Menge. Bei $(i+3j+k) \bmod 8$ gehört
Rest 0 zum Test, Rest 1 zur Validierung und der Rest zum Training.
Für jede Menge mischt Fisher-Yates die zulässigen Rahmen mit einem
eigenen SplitMix64-Strom (9400, 9401 und 9402). Der Generator wählt
je Rahmen zwei verschiedene Tiere. Eine Erweiterung ändert keine
früheren Beispiele. Mit 256, 64 und 64 Folgen entstehen 5.632
Trainingsziele je vollständigem Durchlauf sowie je 1.408 Ziele für
Validierung und Test.

Der Test misst neue Kombinationen bekannter Sätze. Die Tier-Verb-Regeln
sind bekannt. Für ein gegebenes Paar kann ein System ohne Zugriff auf
das Tier höchstens eine der beiden Verbvorhersagen treffen, wenn es
auf die identischen übrigen Eingaben deterministisch antwortet.
Eine Vorhersage allein aus dem letzten Wort kann in der Stichprobe
durch zufällige Häufigkeitsunterschiede vom gleichverteilten Raten
(12,5 %) abweichen. Ein kurzer Prompt aus den ersten sechs Tokens
enthält das Tier noch nicht. Eine frei erzeugte Geschichte kann daher
von der Referenz abweichen und trotzdem in sich stimmig sein.
Sprachqualität auf natürlich entstandenen Texten muss gesondert
gemessen werden.

## Welche älteren Ergebnisse sind vergleichbar?

| Untersuchung | Was tatsächlich trainiert oder gemessen wurde |
|---|---|
| [Prosapilot](text-pilot.md#fortsetzung-auf-10240-updates) | Drei Seeds mit 10.240 Updates und 96 Zielen pro Update. 1,95651 Nats pro Zeichen im Test und 0 von 216 exakten Erstworttreffern bei freier Fortsetzung. |
| [XL mit Seed 17](scale-training.md#abgeschlossener-xl-pilot-mit-seed-17) und [Seed 37](scale-training.md#abgeschlossener-xl-pilot-mit-seed-37) | Rund 100 Mio. Parameter, [26 Bücher, BPE 4.096](../scaling-roadmap.md#modellfamilie-und-zielbudgets), 524.288 Ziele pro Lauf. Je 17,244 und 19,495 Ziele/s gegenüber 214,589 und 244,608 bei der SwiGLU-Referenz. Die Referenz erzielte bei beiden Seeds auf beiden Testbüchern geringere Verluste. |
| [H86 D](h86-joint-protocol.md) und [H88](h88.md) | Fast-Gradienten durch lokale Schreibereignisse. Eine gesonderte standardisierte Ridge-Auslese bewertet sieben Zielpositionen pro Geschichte. |
| [H87](h87-resources.md) | Eine Million Neuronen und 16 Mio. Kanten. Ein technischer Schritt auf 16 Tokens trainierte die Aktivität am Ende der Folge. Das ist keine Messung des Vorhersageverlusts über Buchtext. |
| [H94](../../src/model/fast_training/language.rs) | Der native Kopf bewertet jede Wortgrenze einschließlich Satzzeichen und Ende im Fast-Strom. Verlust in Nats pro Zieltoken des deutschen Modellkorpus. |

Die Vergleichseinheiten unterscheiden sich nach Tokenisierung, Zielen
und Trainingspfad. Die historischen Laufzeiten gelten für die damaligen
Implementierungen und Budgets. Keine der älteren CUDA-Zahlen misst
den Durchsatz dieses Fast-Trainings.

## Technische Prioritäten

1. **Kürzere Aufzeichnung für lange Folgen.** Der [Fast-Trainingspfad](../../src/model/fast_training.rs)
   speichert pro Tick alle Aktivitäten, Spuren und vorherigen Freigaben.
   Auf 64-Bit-Systemen beanspruchen allein diese Felder für $L$ Eingaben
   mit vier Ticks $(4L+1)(4E+12N)$ Byte. Bei einer Million Neuronen,
   16 Millionen Kanten und 22 Eingaben sind es rund 6,30 GiB. Gradienten,
   Modell, Optimierer und Auslese kommen hinzu. Segmentiertes Replay muss
   die [lokalen Detektoren und Referenzaktivitäten](../../src/model/event_stream/activity.rs)
   sowie die Gradienten zum vorigen Schreibereignis über Segmentgrenzen
   erhalten. Prüfkriterium ist die Übereinstimmung von Verlust,
   Schaltzeitpunkten und Update mit der vollständigen Aufzeichnung.
2. **Geräteausführung mit gleichen Übergängen.** Der [Buchtrainer](../../examples/train_text.rs)
   wählt je nach Konfiguration gewöhnliches Sequenztraining, verkürzte
   Rückwärtsrechnung oder Segment-Replay. Die dortige CUDA-Bündelung
   für die [Projektion](../../src/model/replay_head.rs) bietet eine
   Ausgangsbasis. Die Fast-Validierung verlangt derzeit eine CPU.
   Vor GPU-Durchsatzvergleichen sollten die unabhängigen Sequenzen,
   Spuren, Detektoren und Gradienten gemeinsam auf dem Gerät bleiben.
   Verlust und Update müssen sich gegen die CPU prüfen lassen.
3. **Wiederaufnahme prüfen.** Ein [Trainingscheckpoint](../../src/model.rs)
   erfasst Gewichte, Optimierer und Zufallszustand an einer Batchgrenze.
   Für die Wiederaufnahme gehören die Schreibregel, Vokabularreihenfolge,
   Datenposition und Mischreihenfolge zum Versuchsstand. Eine Fortsetzung
   mitten in einem [EventStream](../../src/model/event_stream.rs) benötigt
   darüber hinaus den laufenden Zustand einschließlich noch ausstehender
   Reize. Ein Test über zwei Batchgrenzen sollte die nächste Aktualisierung
   mit einer ununterbrochenen Referenz vergleichen.

Die Korpustests prüfen die Positionen, das Vokabular, die Paarbildung,
die Trennung der Daten und die Stabilität bei geänderter Stichprobengröße.

```bash
cargo test --locked --example fast_language corpus
```
