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

## Gelernte Projektionen bei vorgegebenen Ereignisrollen

```sh
cargo run --offline --locked --release --example key_value_recall -- --projected
```

Der Zusatzversuch ersetzt die festen One-Hot-Schreibvektoren der
deterministischen Kontrolle durch gemeinsam trainierte Schlüssel-
und Abfrageprojektionen. Die Wertprojektion bleibt in allen
Varianten dreidimensional und ist ebenfalls trainierbar. Der
Delta-Speicher lernt seine Retention mit. Der Plan erhält die
Ereignisrollen aus der Eingabegrammatik und liest weiterhin genau
einmal pro Sequenz. Die drei Seeds verwenden dieselben Datensplits,
432 SGD-Updates mit Batchgröße 24 und denselben quadratischen
Fehler gegen den One-Hot-Zielwert. Die trainierbaren Parameter
und die Matrixgröße variieren mit der Schlüsselbreite. Während
eines ausstehenden Schreibzugriffs kommt ein Schlüssel der
jeweiligen Breite zum Matrixzustand hinzu.

| Schlüsselbreite | Parameter | Matrixskalare | Validierungs-MSE | Test-MSE | Testtreffer | Beide Abfragen korrekt | Beide korrekt bei umgekehrter Reihenfolge |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14 | 3 | 0,2337 | 0,2296 | 296/720 | 2/744 | 1/744 |
| 2 | 18 | 6 | 0,1318 | 0,1226 | 499/720 | 274/744 | 256/744 |
| 4 | 26 | 12 | < 0,0001 | < 0,0001 | 720/720 | 744/744 | 744/744 |

Die Resultate zeigen den Unterschied zwischen der lernbaren
Projektion und der vorgegebenen Bestimmung der Ereignisrolle.
Mit vier Dimensionen lernt der Plan einen vollständigen Abruf
für die vier bekannten Schlüssel bei neuen Wertzuordnungen.
Mit schmaleren Schlüsseln bleibt ein Teil der Abfragen ungelöst.
Der Versuchsaufbau trainiert die Projektionen ohne neuronalen
Backbone. Seine MSE-Werte sind mit der Kreuzentropie der
Backbone-Modelle nicht direkt vergleichbar.
[Rohdaten](key-value-recall-projected.csv)

## Abruf nach Überschreiben

```sh
cargo run --offline --locked --release --example key_value_recall -- --projected-overwrite
```

Der Zusatzlauf schreibt nach den vier ursprünglichen Zuordnungen
einen neuen Wert für den zuerst gespeicherten Schlüssel. Für jeden
Kontext werden beide vom alten Wert verschiedenen Ersatzwerte und
alle vier Abfragen geprüft. Der Zielwert des überschriebenen
Schlüssels hängt dadurch vom letzten Schreibereignis ab. Die
anderen drei Ziele bleiben gleich. Additive und Delta-Regel
nutzen je 26 Parameter, zwölf Matrixskalare und 864 SGD-Updates
mit identischen Splits und Initialisierungen je Seed.

| Regel | Validierungs-MSE | Test-MSE | Überschrieben | Unverändert | Beide Abfragen korrekt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additiv | 0,03203 | 0,03211 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| Delta | 0,00390 | 0,00389 | 360/360 | 1.080/1.080 | 1.452/1.452 |

Auch bei umgekehrter Paarreihenfolge sind alle Abrufe korrekt.
Delta erreicht mit dreidimensionalen One-Hot-Zielen einen
niedrigeren quadratischen Fehler bei gleicher Trefferquote.
Der Versuch umfasst genau ein Überschreibereignis pro Kontext
und verwendet vorgegebene Ereignisrollen. Die Rohdaten wurden
in einem zweiten Lauf exakt reproduziert.
[Rohdaten](key-value-recall-overwrite.csv)

## Wiederholte Überschreibungen ohne Nachtraining

```sh
cargo run --offline --locked --release --example key_value_recall -- --projected-repeat
```

Der Zusatzmodus reproduziert das Training mit genau einer
Überschreibung. Auf den zurückgehaltenen Kontexten schreibt er
denselben neuen Wert zwei-, vier- oder achtmal. Der erwartete
Wert jeder Abfrage bleibt gleich. Die Modelle werden zwischen
den Testbedingungen weder nachtrainiert noch neu kalibriert.

| Writes des neuen Werts | Regel | Test-MSE | Aktualisierte Treffer | Unveränderte Treffer | Beide Abfragen korrekt |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Additiv | 0,0321 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 2 | Additiv | 0,1344 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 4 | Additiv | 0,5982 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 8 | Additiv | 1,5570 | 360/360 | 372/1.080 | 0/1.452 |
| 1 | Delta | 0,0039 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 2 | Delta | 0,0081 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 4 | Delta | 0,0147 | 360/360 | 1.080/1.080 | 1.452/1.452 |
| 8 | Delta | 0,0243 | 360/360 | 1.080/1.080 | 1.452/1.452 |

Der additive Fehler steigt schon beim zweiten Schreibzugriff,
bevor sich die Trefferquote ändert. Bei acht Zugriffen betreffen
die zusätzlichen Fehlvorhersagen die unveränderten Schlüssel.
Delta hält in diesem Versuchsbereich sämtliche Treffer, während
auch dort der quadratische Fehler steigt. Die Regeln lernen ihre
Retention jeweils selbst. Der Vergleich untersucht die trainierten
Systeme und isoliert den Effekt der Schreibformel nicht von der
gelernten Retention. Die ursprünglichen Einzelschreibdaten wurden
exakt reproduziert.
[Rohdaten](key-value-recall-repeat-writes.csv)
