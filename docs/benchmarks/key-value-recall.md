# Inhaltsbasierter Schlüssel-Wert-Abruf

```sh
cargo run --offline --locked --release --example key_value_recall
cargo test --offline --locked --example key_value_recall
```

Jede Sequenz enthält vier unterschiedliche Schlüssel mit je einem von
drei Werten. Nach einem Separator folgt der Abfrageschlüssel. Das
Modell sagt ausschließlich den gesuchten Wert voraus. Für jede
Wertzuordnung treten vier zyklische Paarreihenfolgen und alle
vier Abfragen auf. Dadurch steht jeder Schlüssel gleich oft an
jeder Position. Der zweite Testsplit verwendet umgekehrte
Paarreihenfolgen bei denselben zurückgehaltenen Wertzuordnungen.

Der feste Split enthält 54 Trainings-, zwölf Validierungs- und
15 Testzuordnungen. Die Aufteilung erfolgt vor der Expansion in
Reihenfolgen und Abfragen. Drei Seeds trainieren pro Variante
432 Updates mit Batchgröße 24. Der Backbone hat jeweils 32
Neuronen, vier Schichten, Grad vier und vier interne Schritte.
Die Varianten verwenden denselben Backbone ohne Kontext,
dichte Attention mit trainierbaren diagonalen Projektionen ohne
Positionsbias oder assoziatives Delta-Gedächtnis mit trainierbarer
Retention. Die Zusatzparameter und der Kontextspeicher unterscheiden
sich. Der Versuch gleicht Backbone und Trainingsupdates ab.

Die Mehrheitsreferenz gibt den häufigsten Wert im Kontext unabhängig
von der Abfrage aus. Für die Paarmetrik werden innerhalb desselben
Kontexts alle Abfragepaare mit unterschiedlichen Zielwerten geprüft.
Ein Treffer erfordert beide richtigen Vorhersagen. Die Paarmetrik
zeigt damit direkt, ob der Schlüssel die Ausgabe in die richtige
Richtung ändert.

| Mechanismus | Validierungsverlust | Testverlust | Testtreffer | Beide Abfragen korrekt | Testtreffer bei umgekehrter Reihenfolge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mehrheit ohne Abfrage | — | — | 132/240 | 0/248 | 132/240 |
| Backbone | 1,1360 | 1,1162 | 204/720 | 60/744 | 204/720 |
| Dichte Attention | 0,9755 | 0,8977 | 396/720 | 100/744 | 396/720 |
| Delta-Gedächtnis | 1,1105 | 1,0677 | 278/720 | 85/744 | 277/720 |

Die dichte Attention erreicht wie die Mehrheitsreferenz 55 % bei
Einzelabfragen. Sie löst jedoch 100 von 744 Paaren mit verschiedenen
Zielwerten. Bei umgekehrter Reihenfolge bleiben es 100. Das zeigt
eine begrenzte Nutzung der Abfrageschlüssel. Die Mehrheit der Paare
bleibt ungelöst. Die Ergebnisse beziehen sich auf die synthetische
Aufgabe und das verwendete Trainingsbudget.
[Rohdaten](key-value-recall.csv)

## Kontrolle mit expliziten Schreib- und Leseereignissen

Der Benchmark führt zusätzlich eine deterministische Kontrolle für
beide Schreibregeln aus. Der Versuchsaufbau liest aus der Eingabe
ab, welche Tokens Schlüssel, Werte oder Abfragen sind, und versieht
sie mit One-Hot-Vektoren. Ein typisierter Framework-Plan wandelt
aufeinanderfolgende Schlüssel- und Wertereignisse in Writes um und
liest beim Abfrageereignis ausschließlich aus dem vorhandenen
Speicher. Additive und Delta-Schreibregel erreichen jeweils
240 von 240 Einzelabfragen und 248 von 248 Abfragepaaren auf
beiden Testsplits. Die Kontrolle verwendet die Rollen aus der
synthetischen Eingabegrammatik und setzt kein Modelltraining voraus.
Die trainierten Vergleichswerte wurden exakt reproduziert.
