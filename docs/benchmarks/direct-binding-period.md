# Zwei Schritte, drei oder sechs pro Token

Bei drei Schritten lernt das Netz häufiger ein passendes Paar von
Tierlauten. Es erzeugt beide Fortsetzungen einer Szene abhängig von der
ersten Nachfrage nur einmal richtig. Eine Verkürzung der internen
Zeit verbessert hier vor allem die Auswahl der beteiligten Tiere.

| Schritte pro Token | Schritte im Training | Verb-NLL | Erstes Verb richtig / anderer Ort / sonstige | Ganze Antwort | Ohne neue Spuren | Beide Nachfragen |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 688.128 | 1,0583 | 96 / 96 / 0 | 54 | 16 | 2 |
| 3 | 1.032.192 | 0,8474 | 98 / 94 / 0 | 63 | 14 | 1 |
| [4](direct-binding-course.md) | 1.376.256 | 1,5452 | 80 / 78 / 34 | 32 | 12 | 0 |
| 6 | 2.064.384 | 1,3102 | 61 / 63 / 68 | 43 | 13 | 2 |

Alle Werte gelten für 192 vollständige Validierungstexte und 96
Nachfragepaare am Start 14701. Die NLL beider Verben in Nats
verwendet das richtige Präfix. Bei den übrigen Messungen generiert das
Netz ab dem ersten Verb selbst. Das [Protokoll](direct-binding-period-protocol.md)
verlangt mindestens 68 gelöste Paare zur Replikation. Die Testdaten
bleiben unbenutzt. Die drei zusätzlichen CPU-Läufe benötigen zusammen
1.122,41 s bei überlappender Laufzeit und maximal 24.096 KiB RSS pro
Prozess. Das Training umfasst jeweils 344.064 Zielübergänge. Mit der
Schrittzahl ändern sich der Aufwand und die gesamte Reizdauer.

## Warum zwei Schritte überhaupt funktionieren können

Bei synchroner Aktualisierung erreicht eine geänderte Eingabe zuerst
das Eingabeneuron. Pro weiterem Schritt kann die Änderung höchstens
eine Kante überwinden. Das gilt auch für lokale synaptische Spuren,
die nach der Integration beide aktualisierten Endpunkte sehen. Bei
getrennten Ports ohne direkte Verbindung können sich die Ausgaben
während der ersten beiden Schritte daher nur aufgrund älterer Reize
unterscheiden. In „Vom Tor her“ liegt die neue Ortsangabe beim
Start der Verbvorhersage bereits vier Schritte zurück, wenn jedes
Wort zwei Schritte dauert. Das Wort „her“ selbst kann diese
Entscheidung dann noch nicht beeinflussen.

Der [allgemeine Beweis in Lean](https://github.com/SirGator/NERVA_Math/blob/3b3b5aa/src/NERVA/Dynamics/SignalDelay.lean)
setzt identische Anfangszustände, lokale Regeln und einen festen
Graphen während des Vergleichs voraus.
[Die Folgerung für die Tokenverteilung](https://github.com/SirGator/NERVA_Math/blob/3b3b5aa/Token/Memory/SignalDelay.lean)
liefert eine Untergrenze der Verzögerung. Sie garantiert keine
Mindeststärke des ankommenden Signals.

Der [Laufzeittest](../../src/model/neural_token/period_tests.rs)
wiederholt nach zwei Trainingsupdates dieselbe fünf Wörter lange
Vorgeschichte für alle acht Eingaben. Ohne direkte Verbindung bleiben
die ersten beiden Logit-Vektoren jeweils gleich. Im dritten unterscheiden
sich die Ergebnisse für Token 0 gegenüber jedem anderen Token. Mit
einer zusätzlichen direkten Synapse vom Eingang 0 zum Ausgang 0
entsteht dieser Unterschied bereits im zweiten Schritt. Beide
Kontrollen bestehen mit aktiver und deaktivierter Spurbildung.

```sh
cargo test --locked --release --features checkpoint --lib period_tests
python3 -B docs/benchmarks/tools/direct_course.py --periods --report docs/benchmarks/direct-binding-period
```

[Verläufe](direct-binding-period/results.tsv) und
[freie Fortsetzungen](direct-binding-period/free.tsv)
