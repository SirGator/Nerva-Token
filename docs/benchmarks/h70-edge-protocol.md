# H70-B · Zeitlich begrenzte Übertragung an den Graphkanten

Plan vor der ersten Messung, 26. Dezember 2026. A und A2 prüfen eine
assoziative Matrix hinter dem Graphen. Hier soll die Speicherung auf den
vorhandenen Synapsen des iterativen NERVA-Token-Graphen stattfinden.

## Modell

Der deterministische kontinuierliche Token-Graph aus
`TokenModel::from_size_with_seed` hat 128 Neuronen, vier Schichten,
16 ausgehende Kanten pro Neuron und vier interne Schritte pro Token.
Die initialisierten Embeddings und die kalibrierten Grundgewichte sind
fest. Das Modell bekommt dieselben vier Schlüssel und drei Werte wie
in A. Für Lesen und Schreiben eines Schlüssels verwenden wir hier
dasselbe Symbol. Die Operation (Aufnahme, Ablenkung oder Abfrage) gibt
der Versuch vor. Damit prüfen wir die Speicherkapazität unter
kontrollierter Ansteuerung. A und B haben unterschiedliche Ressourcen
und sind kein Leistungsvergleich.

Für jede Kante e von i nach j gibt es genau einen zusätzlichen
FP32-Wert s. Beim Schreiben wird die vorangegangene Präsynapsenaktivität
mit der aktuellen Postsynapsenaktivität gekoppelt. Die Spur wirkt erst
beim Lesen. Für die Aktivität z verwenden wir die je Zelle anhand der
sieben einzelnen Inhaltssymbole aus Ruhe standardisierte Aktivität,
auf das Intervall [−1, 1] begrenzt. Eine konstante Zelle hat z = 0.
Die Eingangsfolge enthält vier Schlüssel-Wert-Paare, Fülltokens und
einen Schlussmarker. Nach jeder Eingabe gilt

```
s_e(t+1) = clip(ρ_e s_e(t) + 0,225 g(t) p_e z_i(t−1) z_j(t), −0,9, 0,9)
w_eff,e  = w_e (1 + s_e)
```

p ist +1 für erregende und −1 für hemmende Quellen. Das Vorzeichen
bewirkt, dass korrelierte Aktivität den erregenden Anteil verstärkt und
den hemmenden Anteil verringert. g ist bei den vier Wertpositionen 1,
sonst 0. Ein Störarm erlaubt zusätzliche Schreibvorgänge im Fülltext.
Die Spuren altern in jedem Fall an jeder Tokenposition. Beim Reset
bleiben allein die Kantenfaktoren erhalten. Auf einer isolierten Kopie
des Graphen wird die wirksame Übertragung eingestellt. Jeder Schlüssel
wird unabhängig abgefragt. Für die Antwort steht nur der nach dem
Abfragereiz erreichte neuronale Zustand zur Verfügung.

Ein gemeinsamer linearer Ausgabekopf mit drei Klassen wird pro Modell
auf den 54 Trainingsbelegungen und vier Rotationen aus A angepasst.
Eingabe sind die 128 Neuronenaktivitäten nach der Anfrage, standardisiert
anhand des Trainingssatzes. Ziel ist das jeweilige One-Hot-Symbol.
Ridge-Regression mit mittlerer quadratischer Abweichung und 10⁻⁵
L2-Strafe auf die Koeffizienten, freier Bias. Training nach 0 und 16
gemischten Fülltokens ohne Aktivitätsreset, langsame Retention 0,9995.
Danach werden Kopf, Kalibrierung, Graph und alle Zeitkonstanten
eingefroren. Es gibt keinen trainierbaren Zugriff auf die Kantenspur.
Das Experiment erfasst geschlossene Auswahl unter drei Werten.

## Entscheidung

Modell-Seeds 601, 607, 613, 617, 619, 631, 641, 643, 647, 653.
Test mit den 15 reservierten Belegungen, allen 16 zurückgehaltenen
Schreibreihenfolgen und allen vier Anfragen je Präfix. Füllfolge
aus permutierten Blöcken aller sieben Inhaltssymbole, Seed 701 im
Training und 709 im Test. Verzögerungen 0, 16, 64, 256, 1.024.
Die beiden Paarmaße und die Löschkontrolle aus A gelten weiterhin.
Hauptarm ist das Modell mit einheitlicher langsamer Retention.

* Verfügbarkeit nach Aktivitätsreset bei 1.024 Fülltokens erfordert
  mindestens 20 Prozentpunkte Vorteil auf beiden Paarmaßen gegenüber
  dem gemeinsamen Löschen bei mindestens 8/10 Modell-Seeds. Ohne Spur
  und Aktivität muss die Schreibpaarzahl bei null liegen.
* Robuste Erhaltung erfordert zusätzlich höchstens fünf Prozentpunkte
  Verlust durch den Reset gegenüber dem intakten Arm auf beiden Maßen
  bei mindestens 8/10 Seeds.
* Bei gelöschter Aktivität werden inhibitorische Kanten oder gleich
  viele zufällig gewählte exzitatorische Kanten während der Anfrage
  abgeschaltet. Für einen spezifischen Beitrag der inhibitorischen
  Kanten fordern wir mindestens fünf Prozentpunkte Verlust bei den
  Abfragepaaren gegenüber beiden Kontrollen bei mindestens 8/10 Seeds.
  Eine Läsion bei festem Kopf kann eine Verteilungsverschiebung erzeugen.
* Verglichen werden bei identischer Spurenzahl konstante Retentionen
  0,98, 0,98975, 0,9995 und 1 sowie eine hälftige Mischung von 0,98
  und 0,9995. Die beiden Gruppen werden je Seed zufällig zugewiesen.
  Eine Überlegenheit der Mischung erfordert nach Reset mindestens fünf
  Prozentpunkte Vorsprung über die beste einheitliche Skala, gemittelt
  über die fünf Verzögerungen, auf beiden Paarmaßen bei 8/10 Seeds.
  Die Anpassung des Kopfes an 0,9995 kann diese Skala begünstigen.
* Zusätzliche Kontrollen entfernen die Spur bei erhaltener Rekurrenz,
  öffnen das Schreiben während der Ablenkung oder vertauschen die
  Kantenbelegung der Spur. Bei nur einem Berechnungsschritt aus Ruhe
  darf die gespeicherte Spur die Antwort nicht ändern, da alle Quellen
  zu Beginn der Anfrage inaktiv sind.

Die bekannte Schreibphase ist eine starke Hilfe. Der Versuch prüft
eine konstruierte lokale Übertragungsregel. Ein erfolgreicher Versuch
würde die hinreichende Kombination in diesem Aufbau zeigen. Ein
Nachweis für automatisch gewählte Schreibzeitpunkte oder für Buchtext
erfordert eigene Messungen.
