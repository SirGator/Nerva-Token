# Die nutzbare Wirkung der Vorgeschichte fällt nach zwei Tokens stark ab

Die positive Übertragung hat die [Verknüpfung benachbarter
Reize](direct-local-interaction.md) messbar verbessert. Bleiben die
letzten drei Tokens vor einem Ziel unverändert, kostet ein anderer
Textanfang jedoch nur **0,00575 Nats**. Der isolierte Beitrag der
kurzfristigen Synapsenspuren liegt bei **−0,00025 Nats**. Beide
[vorab gesetzten Grenzen](direct-local-history-protocol.md) werden
verfehlt. Bei einem oder zwei unveränderten Tokens wirkt sich die
Vorgeschichte noch deutlich auf die richtige Fortsetzung aus.

## Tausch zwischen zwei Verläufen

Für jedes Paar aus zwei Abschnitten eines Buches laufen zwei Kopien
desselben eingefrorenen Netzes. Bei gleich langer Vorgeschichte
tauschen wir die temporären Verstärkungen der Synapsen. Der übrige
Zustand inklusive der lokalen Bedingungen für spätere Schreibvorgänge
bleibt erhalten. In zwei weiteren Zweigen bleiben alle Komponenten
zusammen. Beide Netze erhalten jeweils auch die Fortsetzung des
anderen Textes. So ergeben sich für jedes natürliche Ziel vier
Bedingungen. Der [Versuch](../../examples/neural_signal/library/exchange.rs)
verwendet die vorhandenen Diagnosepunkte und `exchange_synaptic_traces`.
Der Generationspfad bleibt unverändert.

| Gehaltene Tokens k | Mehrverlust S | Mehrverlust P | Davon Spuren P | Davon übriger Zustand P | Andere Gewinner P | KL bei P |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,017949 | 2,940591 | 0 | 2,940591 | 17.844 | 2,927787 |
| 1 | 0,462004 | 0,496001 | −0,000139 | 0,496140 | 12.282 | 0,487734 |
| 2 | 0,056712 | 0,053562 | −0,000209 | 0,053771 | 3.699 | 0,040493 |
| **3** | **0,006731** | **0,005748** | **−0,000251** | **0,005999** | **1.150** | **0,005353** |
| 4 | −0,000342 | −0,000227 | −0,000240 | 0,000013 | 414 | 0,000645 |
| 6 | −0,000014 | −0,000137 | −0,000118 | −0,000019 | 143 | 0,000058 |
| 9 | −0,000010 | −0,000065 | −0,000140 | 0,000074 | 112 | 0,000033 |
| 11 | −0,000065 | −0,000181 | −0,000170 | −0,000010 | 80 | 0,000024 |

S verwendet die bisherige vorzeichenbehaftete Übertragung. P beginnt
das gemeinsame Training mit den gleichen Quellpartnern und aktiviert
dabei die positive Übertragung. Mehrverlust, andere Gewinner und
KL-Divergenz beziehen sich auf den vollständigen Tausch gegenüber
dem unveränderten Text. Die beiden Beiträge sind jeweils über
die Herkunft der anderen Komponente gemittelt.

## Unterschied zwischen Wirkung und Nutzen

Bei P und k = 3 erhalten wir für 18.432 Entscheidungen auf den
acht Graphen die folgenden Werte. Die tatsächlichen 2.304 Zielstellen
sind in allen Graphen gleich.

| Zustand vor den letzten drei Tokens | NLL | Treffer | Andere Gewinner |
|---|---:|---:|---:|
| O, beide Anteile eigen | 3,207619 | 3.510 | 0 |
| T, fremde Spuren | 3,207355 | 3.501 | 140 |
| R, eigene Spuren im fremden Zustand | 3,213604 | 3.458 | 1.133 |
| A, beide Anteile fremd | 3,213367 | 3.452 | 1.150 |

Allein ein Wechsel der Spuren verändert 140 Gewinner. Der Verlust
sinkt dabei leicht, zugleich gehen neun Treffer verloren.
Die Wechselwirkung A − R − T + O beträgt 0,000026 Nats. Auf allen
acht Graphen ist der Beitrag der Spuren zur Verringerung des
Verlustes negativ. Die drei Buchmittel betragen +0,000033,
−0,000044 und −0,000741 Nats. Diese kleinen Unterschiede sind
kein Beleg für einen allgemeinen Schaden durch kurzzeitige
Plastizität. Das Ergebnis gilt für den hier erlernten Zustand,
diese Schätzung und den Ausschnitt aus drei bekannten Büchern.

## Prüfungen und Aufwand

Jeder unveränderte Zweig stimmt an allen 135 Ausgängen bitgenau mit
dem ununterbrochenen Verlauf überein. Bei k = 0 verändert der Tausch
der Spuren vor dem nächsten Tick die Ausgabe in keinem Fall.
Die ursprünglichen Trefferzahlen und NLL stimmen zusätzlich mit
der unabhängigen Messung aus der Reizkreuzung überein. Die
[16 CPU-Läufe](direct-local-history/) benötigten zusammen 4.034,38 s
Laufzeit bei höchstens 53.288 KiB RSS je Prozess.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_history.py
python3 -B docs/benchmarks/tools/direct_local_history.py --export-dir NEU --models MESSUNGEN --books BUECHER --jobs 6
~~~
