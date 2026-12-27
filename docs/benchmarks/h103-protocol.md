# H103 · Verteilung der Startkontakte

Nach dem [Vergleich der Signalstärken](direct-signal-protocol.md)
prüfen wir, ob mehr Kontaktmöglichkeiten zwischen den festen Ports
und dem rekurrenten Inneren die Sprachvorhersage verbessern. Diese
erste Messung zu H103 betrachtet die Topologie. Selbstorganisierte
Spezialisierung einzelner Zellen erfordert weitere Evidenz.

## Kontrolle

Die Eingabe umfasst 135 Zellen, der Innenbereich 730 und die Ausgabe
135. In jedem Netz gibt es 16.000 plastische Synapsen. Die mittlere
Ausgangszahl ist 16. Es gibt keine direkte Eingabe-Ausgabe-Kante.
Alle Ausgänge können auf den Innenbereich zurückwirken.

| Aufbau | Eingabe → Innen | Innen → Innen | Innen → Ausgabe | Ausgabe → Innen |
|---|---:|---:|---:|---:|
| balanced | 2.160 | 9.520 | 2.160 | 2.160 |
| input | 5.400 | 6.280 | 2.160 | 2.160 |
| output | 2.160 | 6.280 | 5.400 | 2.160 |
| broad | 5.400 | 3.040 | 5.400 | 2.160 |

Die Zufallsziehung im Framework behält die gemeinsamen Kanten zwischen
kleineren und größeren Projektionen. Für dieselben Endpunkte bleiben
Startgewicht und Vorzeichen gleich. Die 3.240 zusätzlichen Kontakte
jeder Verbreiterung kommen aus dem Budget für innere Verbindungen.
Die Obergrenze der eingehenden Gewichtssumme entsteht wie in H101 aus
dem jeweiligen Startgraphen. Die Kontaktdichte kann deshalb auch die
Gewichtsbegrenzung während des Trainings beeinflussen.

Wir verwenden 13501–13503, Lernrate 0,004, Startfaktor 1,
Temperatur 0,125 und Einzelbias auf beiden H101-Aufgaben. Die
Trainingsmenge und Phasen bleiben gleich. Die ursprüngliche H101-
Verdrahtung mit diesen Einstellungen dient als zusätzliche Referenz.
Pro Korpus vergleichen wir zuerst broad mit balanced. Eine Verbesserung
der NLL um mindestens 0,02 Nats in jedem Seed zählt als konsistenter
Gewinn. Die beiden einseitigen Änderungen und die Differenz der
Unterschiede dienen der Diagnose.

## Freie Fortsetzung und Transfer

Wir prüfen zusätzlich die **Form** einer freien Geschichte. Der
Mittelteil wird aus mehreren gleichberechtigten Sätzen gezogen.
Für eine gültige Fortsetzung akzeptieren wir jeden der 16 vollständigen
Zwischensätze, jedes der vier Übergangswörter sowie das zum vorgegebenen
Tier passende Verb. Punkt, Pronomen und Ende müssen an den vorgesehenen
Stellen stimmen. Der Decoder sieht diese Prüfung ausschließlich im
Nachhinein. Wir speichern alle freien Wortfolgen, auch Fehlversuche.
Ein Paar zählt, wenn beide Fortsetzungen die Form und die jeweiligen
Verbziele erfüllen. Das Kriterium ist spezifisch für die kleine
Testgrammatik. Bewertet werden die ursprünglichen 64 Testfolgen
und für die freie Form zusätzlich die nächsten 256 ungenutzten
Testfolgen der gleichen Aufteilung. Für die Graphvergleiche werden
die erweiterten Daten bis zum festgelegten Ende des Trainings
zurückgehalten. Kein Lauf verwendet Zusatzgewichte für Verben.
