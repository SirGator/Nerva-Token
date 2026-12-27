# H104 · Neue Signalwege aus zeitlich gepaarten Reizen

**Die lokale Regel verbindet in 192 von 192 Fällen die richtigen Zellen.**
Nach der Bildung genügt der Reiz allein für den richtigen Gewinner.
Bei der vorab festgelegten Kantenstärke 0,1 bleibt jede dieser Antworten
unter der Mindeständerung von 0,005. Damit besteht der Hauptversuch
**0 von 24** Fällen. Ein explorativer Durchgang mit stärkeren neuen
Kanten erfüllt dieselben Kriterien in allen 24 Fällen.

[Protokoll](h104-token-protocol.md) · [Versuch](../../examples/neural_formation.rs) ·
[Hauptdaten](h104-token.tsv) · [Zusatzmessung](h104-token-strong.tsv) ·
[Auswertung](tools/h104_token.py)

## Wie ein fehlender Pfad entsteht

In [H102](h102-growth.md) ergänzten Relais vorhandene Wege. Hier
existiert zunächst kein gerichteter Weg von den acht Reizen zu den
16 Ausgängen. Acht weitere Eingabetokens treiben jeweils einen
Kontextausgang. Die Ausgänge für die Reiztokens haben keine
eingehenden Kanten, nehmen aber an der Auswahl unter allen 16 teil.

```text
Reiz Sᵢ  →  Xᵢ  ── neue Kante ──→  Yⱼ  →  Ausgang für Cⱼ
                                  ↑
                          Kontexttoken Cⱼ
```

Der [Framework-Beobachter][selector] erhält acht mögliche Zielzellen
und prüft pro Ziel 15 lokale Quellen. Er misst die zentrierte
Kovarianz der Quellaktivität im vorigen und der Zielaktivität
im aktuellen Tick, jeweils als Betrag der Aktivität. Nach 768
Ticks darf für jedes Ziel die Quelle mit der höchsten Kovarianz
ab 0,0015 einen Kontakt bilden. Das [direkte Tokenmodell][install]
fügt die neuen Kanten zwischen den Sitzungen ein. Der Versuch prüft
alle 24 alten Kanten auf unveränderte Eigenschaften sowie den Schutz
vor erneutem Einbau aus demselben Beobachtungsfenster.

Die Prüfung beginnt für jeden Reiz aus Ruhe und mit leeren Spuren.
Nach vier Ticks muss der richtige Ausgang strikt gewinnen. Die
Aktivitätsänderung bezieht sich auf denselben Ausgang nach vier
Ticks ohne Reiz. Vor der Bildung sind alle Reizantworten identisch
zur Stille, alle einzelnen Kontextantworten bereits korrekt.

## Unmittelbar nach Bildung, vor dem ersten Gradienten

| Beobachtung | Neue Kanten | Davon zur Sollzelle | Richtige Reizantworten | Antworten nach alternativer Zuordnung | Richtige Kontextantworten |
|---|---:|---:|---:|---:|---:|
| Fixed · Bildung gesperrt | 0 | 0 | 0 | 0 | 192 |
| Paired · passende Folge | 192 | 192 | 192 | 0 | 192 |
| Shift · feste Verschiebung | 192 | 0 | 0 | 192 | 192 |
| Balanced · jedes Paar gleich oft | 0 | 0 | 0 | 0 | 192 |

Je Zeile werden drei Ausgangsgraphen mit je acht Umnummerierungen
und acht Zuordnungen zusammengefasst. Das sind 192 Prüfungen mit
gemeinsam genutzten Graphen. Alle Arme enthalten gleich viele
Vorkommen jedes Eingabetokens. Shift zeigt, dass die Regel einer
anderen stabilen Korrelation folgt. Bei Balanced liegt selbst die
höchste Kovarianz unter 0,000214. Bei Paired beträgt die niedrigste
Kovarianz der Sollpaare 0,001981, die übrigen sind negativ.
Diese Werte werden zusätzlich über direkte Produktsummen berechnet.

## Wie stabil ist die Entscheidung beim Weiterlernen?

Nach der Messung erhalten alle Modelle 64 Updates mit je acht
überwachten Vorhersagen derselben Zuordnungen. Die folgende Tabelle
bezieht sich auf Paired. Die Auswertung mit Gewicht 0,4 wurde nach
Sichtung des Hauptlaufs hinzugefügt. Sie verwendet als neuen Startwert
die Mitte des Intervalls der bestehenden Kantengewichte.

| Neue Kanten | Stand | Kleinste Änderung | Mittlere Änderung | NLL in Nats | Strikte Treffer | Nach Abzug der Ruheantwort |
|---|---|---:|---:|---:|---:|---:|
| 0,1 | Nach Bildung | 0,001354 | 0,001682 | 2,7600 | 192 | 192 |
| 0,1 | Nach Training | 0,002654 | 0,003285 | 2,5221 | 61 | 192 |
| 0,4 | Nach Bildung | 0,005444 | 0,006769 | 2,7219 | 192 | 192 |
| 0,4 | Nach Training | 0,007441 | 0,009150 | 2,4422 | 116 | 192 |

**Trotz niedrigerem Verlust geht ein Teil der richtigen Entscheidungen
verloren.** Nach Training beträgt die mittlere Spannweite der acht
Kontextausgänge bei Stille 0,01151 bzw. 0,01375. Zieht man bei der
Auswertung jedem Ausgang seine eigene Ruheaktivität ab, gewinnt
der Sollausgang wieder in allen 192 Fällen. Diese Diagnose verändert
weder das Training noch die native Ausgabe. Auch in Shift gibt es nach
Training 20 bzw. 16 Solltreffer, obwohl sich der zugehörige Ausgang
gegenüber Stille kein einziges Mal ändert. Sämtliche ursprünglichen
Kontextantworten bleiben in allen Bedingungen erhalten.

Die beiden Zellenbänke, ihr gemeinsamer Suchradius, das feste Zeitmuster
und die Zuordnung zwischen Kontext und Ausgang sind vorgegeben.
Die beobachtete Paarung legt die fehlende Verbindung fest. Die Aufgabe
testet weder freie Wahl der Zielregion noch Sprachverstehen. Für den
Transfer sind konkurrierende Aufgaben, Ablenkung und durchgehende
Verarbeitung ohne Episodenreset offen.

## Reproduktion

```bash
cargo test --locked --release --example neural_formation
cargo build --locked --release --example neural_formation
out=$(mktemp -d)
target/release/examples/neural_formation > "$out/default.tsv"
target/release/examples/neural_formation --strong > "$out/strong.tsv"
cmp "$out/default.tsv" docs/benchmarks/h104-token.tsv
cmp "$out/strong.tsv" docs/benchmarks/h104-token-strong.tsv
python3 -B docs/benchmarks/tools/h104_token.py
```

Je Graph, Zuordnung und Arm fallen 768 Ticks für die Kontaktwahl,
204 Ticks für die drei Auswertungen und 2.048 Vorwärtsticks für
512 überwachte Ziele an. Die beteiligten Graphen besitzen 48 Zellen
und je nach Bildung 24 oder 32 Kanten. Beide vollständigen Läufe
zusammen benötigten nach dem Bau hier 0,95 Sekunden auf einem
Ryzen 9 7900X, bei höchstens 12.104 KiB Prozessspeicher. Die Wiederholung
ergab zwei bytegleiche Tabellen. Die ursprünglichen 16 Spalten des
Hauptlaufs blieben beim Ergänzen der drei Diagnosewerte identisch.

[selector]: https://github.com/SirGator/NERVA/blob/298c332c81ead97b2ceb133d750a7609dc3ac957/src/development/activity_formation.rs
[install]: ../../src/model/neural_token.rs
