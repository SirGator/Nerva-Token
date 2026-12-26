# H70-I · Entsteht selektiver Abruf aus der lokalen Dynamik?

## Ausgangspunkt und Geltungsbereich

Die explizite Leseregel aus [H70-H](h70-multigraph.md) nähert sich
dem offenen Lesen stark an. Wir untersuchen die Alternative, dass
lokale Aktivitätsverläufe und Konkurrenz die Verarbeitung einer
bereits gespeicherten Spur verbessern. Sämtliche Eingaben bis zum
Schlussmarker verwenden dieselbe offene Leseregel und dieselbe
Schreibregel aus F mit (−0,5, 12, 9, 8) und Erhalt 0,9995.

Die Intervention beginnt beim Abruf. Aus der gleichen Spur gehen vier
unabhängige Anfragen mit je vier rekurrenten Schritten hervor. Neuronen
und zusätzliche Übertragungszustände beginnen jede Anfrage aus Ruhe.
Die Spur bleibt währenddessen unverändert. Damit kann eine Variante
keinen eigenen Inhalt über die Ablenkungsphase retten. Ein Vorteil
muss aus der Verarbeitung der Spur und dem dazu passenden Lesekopf
kommen. Der Versuch isoliert Abruf innerhalb einer synthetischen
Aufgabe. Er misst weder fortlaufende Textgenerierung noch die Biologie
einzelner Rezeptortypen.

## Vorhandene Mechanismen im Framework

* [Iteration und Aggregation](https://github.com/SirGator/NERVA/blob/25fee51/src/runtime/iterative/execution.rs)
  bieten rekurrente Schritte, langsamen Zellzustand, lokale Spuren,
  Wiedergabe gespeicherter Zustände und das bisherige Lesegatter.
* [Routing](https://github.com/SirGator/NERVA/blob/25fee51/src/runtime/iterative/routing.rs)
  unterscheidet erregende und hemmende Kanäle. Das Eingangsbudget
  wählt Kanten aus. Hier behalten wir die volle Verschaltung und
  das in allen Armen gleiche [Soft-Routing](../../src/model.rs)
  mit Bias 0 und Verstärkung 0,5 bei. Es moduliert das Grundsignal
  anhand der Quellaktivität. Es hat keinen direkten Zugriff auf die Spur.
* [Kurzfristige Freisetzung](https://github.com/SirGator/NERVA/blob/25fee51/src/core/synapse.rs)
  und [chemische Modulation](https://github.com/SirGator/NERVA/blob/25fee51/src/neuromodulation/mod.rs)
  verwenden eigene Ereignis- und Zeitmodelle. Im kontinuierlichen
  Tokenpfad fehlen die unten definierten lokalen Zustandsübergänge.

Wir erweitern die kontinuierliche Aggregation optional. Die bisherige
Dynamik bleibt der Standard. Die folgenden Gleichungen sind gewählte
funktionale Modelle mit dimensionslosen Zeitschritten.

## Dynamik

Vor jedem Schritt verwenden alle Kanten dieselben bisherigen Ausgaben.
xᵢ ist die auf [−1, 1] begrenzte Ausgabe von Neuron i. qⱼ bezeichnet
das Mittel der Beträge der eingehenden Quellaktivitäten an j, bⱼ das
entsprechende Mittel nur über hemmende Eingänge. Leere Mittel sind null.
Die Zustände starten bei null. Die Parameter C, D, E, F liegen in [0, 1].

    hᵢ'  = 0,5 hᵢ  + 0,5 bᵢ
    aᵢⱼ' = 0,5 aᵢⱼ + 0,25 |xᵢ| (1 + |xⱼ|)
    mⱼ'  = 0,75 mⱼ + 0,25 (qⱼ − |xⱼ|)

    Iᵢⱼ = Iᵢⱼ(offen) (1 + D aᵢⱼ') (1 − C hᵢ') (1 + E mⱼ')
    uⱼ = Summe der Iᵢⱼ
    vⱼ = sign(uⱼ) max(0, |uⱼ| − F qⱼ)

Die offene Übertragung enthält das signierte Gewicht, das bisherige
Routing, die Ausgabe der Quelle und den Faktor 1 + sᵢⱼ. Der Begriff
hemmend bezieht sich auf die Kanalpolarität. Das Vorzeichen der
Quellaktivität kann das Vorzeichen des Beitrags umkehren.
Die dynamischen Faktoren wirken auf
das ganze Signal. Die präsynaptische Hemmung an i beeinflusst dessen
ausgehende Kanten. Die Rezeptorvariable gehört zur einzelnen Kante,
die Modulation zu den Eingängen einer Zielzelle. Die Konkurrenz
verringert schwache rekurrente Summen durch eine von Nachbarn abhängige
Schwelle. Der äußere Antrieb kommt erst danach hinzu. Die neu
berechneten Ausgaben wirken im Folgeschritt auf die lokalen Zustände
zurück. Weder der Tokenname noch die richtige Antwort steuern die
Dynamik. Die Stärken bleiben über alle Schritte und Kanten gleich.

## Arme und Auswahl vor dem Abschlusstest

| Arm | Intervention während der Abfrage |
|---|---|
| A | Offenes Lesen |
| B | Bisheriges Lesegatter aus H70-H mit (6, 8, 4, 6, 0) |
| C | Nur präsynaptische Hemmung |
| D | Nur Rezeptordynamik |
| E | Nur lokale Aktivitätsmodulation |
| F | Nur neuronale Konkurrenz |
| G | Beste der elf Kombinationen mit mindestens zwei Mechanismen |
| H | Gemeinsame Anpassung der aktiven Stärken aus G und des Lesekopfs |
| Instant | Wie H mit momentanen Gleichgewichtswerten statt h, a und m mit Verlauf |
| Erased | Wie H mit seinem Lesekopf und vor der Abfrage gelöschter Spur |

Nur B verwendet das explizite Lesegatter. Instant verwendet in jedem
Schritt bᵢ, |xᵢ|(1 + |xⱼ|)/2 und qⱼ − |xⱼ| direkt. So stimmen die
Gleichgewichte bei konstanten Aktivitäten überein. Alle Arme enthalten
weiterhin die rekurrente neuronale Dynamik.

Wie in [F](h70-joint-protocol.md) und [G](h70-read-protocol.md)
verwenden wir 54 Trainingsbelegungen für den gewichteten linearen
Ridge-Kopf und 12 Validierungsbelegungen. Die Anpassung verwendet 0,
16 und 64 Fülltokens, vier Rotationen und nur Wechsel innerhalb der
jeweiligen Teilmenge. Wir minimieren die mittlere negative
Log-Likelihood (NLL) mit gleichem Gewicht je Antwortart, Länge
und Initialisierung. Jeder Kandidat bekommt je Initialisierung einen
neu trainierten Kopf. Die neuronalen Grundgewichte bleiben fest.

1. Auf den Initialisierungen 1701 bis 1706 vergleichen wir A, B und
   alle 15 nichtleeren Teilmengen von C bis F. Aktive Stärken sind 0,5,
   die übrigen null. G ist unter den Kombinationen mit mindestens zwei
   aktiven Komponenten die mit der kleinsten mittleren NLL.
   Bei Gleichstand gilt die Reihenfolge nach Anzahl, dann alphabetisch.
2. Für H prüfen wir in zwei Runden sämtliche Vorzeichenkombinationen
   gleichzeitiger Änderungen der aktiven Stärken, zuerst ±0,25, dann
   ±0,125 um den jeweiligen Gewinner. Die Reihenfolge ist C, D, E, F,
   je Achse zuerst minus. Nur strikte Verbesserung zählt. Ein Gleichstand
   mit dem Ausgangspunkt lässt ihn unverändert. Inaktive Komponenten
   bleiben inaktiv. Die Suche optimiert Stärken und Lesekopf zusammen
   durch direkte Suche und erneute Regression.
3. Wir frieren G und H ein und vergleichen alle Arme außer Erased
   auf sechs weiteren Initialisierungen 1751 bis 1756 mit unveränderten
   Validierungseingaben. Diese Diagnose ändert keine Auswahl. Im
   Abschlusstest wird nur der Kopf je Initialisierung auf den
   Trainingsbelegungen neu angepasst.

## Abschlusstest

Die Initialisierungen 1801 bis 1810 und die vier Füllseeds 1901, 1903,
1907 und 1909 werden erst im Abschlusstest verwendet. Jede
Initialisierung sieht alle vier Füllfolgen. Auf der zyklischen Topologie
bleiben 128 Neuronen und 2.048 Kanten fest. Die 15 Testbelegungen und
16 Reihenfolgen sind wie bisher vom Kopftraining getrennt. Geänderte
Endbelegungen können mit dem Training überlappen.

Maß ist immer der Anteil [vollständiger Treffer aus E](h70-update-protocol.md)
unter allen 960 Fällen je Zelle. Alle vier Antworten müssen vor der
Änderung und nach beiden möglichen Änderungen korrekt sein. Die
vier Füllfolgen werden je Graph gleich gewichtet. Bei Länge null
sind sie identisch. Wir entscheiden jede Frage getrennt. Mindestens
acht von zehn Initialisierungen müssen jeweils alle Bedingungen erfüllen.

1. **Abrufnutzen.** H liegt bei Länge 64 mindestens fünf Prozentpunkte
   über A und über B und bleibt bei 0 und 16 jeweils höchstens fünf
   Punkte hinter A zurück.
2. **Eigener Verlauf.** H liegt bei 64 mindestens zwei Punkte über Instant.
3. **Kombinationsnutzen.** G liegt bei 64 mindestens zwei Punkte über
   jedem der Einzelarme C, D, E und F.
4. **Gemeinsame Anpassung.** H liegt bei 64 mindestens zwei Punkte über G.

Für einen Befund zugunsten der zeitabhängigen Auswahl verlangen wir
sowohl Abrufnutzen als auch einen eigenen Beitrag des Verlaufs.
Wir berichten auch negative Ergebnisse und nehmen keine nachträgliche
Auswahl des besten Testarms vor.
