# Verstärkung und gelernte Zeitkonstanten im direkten Sprachmodell

Im [Vergleich der Übertragungsstärke](direct-local-response-protocol.md)
erzielte die höchste geprüfte Steigung g = 2 bei nomineller Schwelle
null den geringsten mittleren Validierungsverlust. Die Bestätigung
dieser Auswahl läuft noch. In einem früheren [Vergleich der
Zellparameter](direct-intrinsic.md) waren dieselben Optimierer bei
Übertragung beider Aktivitätsvorzeichen wenig wirksam. Hier kreuzen
wir diese Faktoren bei lokaler Kontaktbildung.

## Einstellungen

Auf 16440 bis 16442 bildet jeder Graph seine Ausgangskontakte
einmalig in 80 Fenstern mit der ursprünglichen positiven
Übertragung bei g = 0,5. Alle Varianten eines Graphen übernehmen
dieselben Partner und starten die verbleibenden 944 gemeinsamen
Schritte mit denselben Beträgen und Versätzen. Die festen direkten
Ein- und Ausgabeneuronen und die 16.384 Textblöcke bleiben gleich.

Wir verwenden nach der Bildung alle 24 Kombinationen.

* Die positive Übertragung hat g = 2, 3, 4, 6, 8 oder 16 mit
  dem kleinsten FP32-Grenzwert über 0,5. Alle beginnen nahe
  null mit derselben rechtsseitigen Steigung im reellen Modell
  mit Grenze 0,5. Bei wachsender Aktivität steigt der übertragene
  Anteil für größere g schneller an.
* Der Zellversatz folgt entweder den normalen SGD-Schritten
  oder AdamW mit einem Zehntel der jeweiligen Graphlernrate.
* Die unmittelbare Rückkopplung der vorigen Zellaktivität startet
  bei 0,3. Wir lernen sie wie bisher gemeinsam oder pro Zelle
  mit AdamW und der jeweiligen Graphlernrate.

Wir messen die drei Zellgruppen getrennt nach Versatz und
Rückkopplung. Der individuelle Modus darf bis zu 525 zusätzliche
Freiheitsgrade und die zugehörigen Trainingsmomente verwenden.
Die zusätzlichen Momente gehören nicht zum Betriebszustand.

## Auswertung

Referenz ist g = 2 mit normalem Versatz und gemeinsamer Rückkopplung.
Wir vergleichen die mittlere NLL auf pg12, pg45 und pg36 nach
1.024 Fenstern. Bei Gleichstand entscheiden mehr richtige Gewinner,
dann weniger zusätzliche Momentpaare, dann kleinere Steigung und
zuletzt die oben angegebene Reihenfolge der beiden Optionen.
Wir berichten den Beitrag der einzelnen Faktoren und der gemeinsamen
Änderung der Zelloptimierung bei jeder Steigung.

Bei mindestens 0,01 Nats Vorteil im Mittel und einem Gewinn auf
jedem der drei Graphen prüfen wir die Auswahl auf 16443 bis 16450.
Dort vergleichen wir mit der Referenz und mit derselben Steigung bei
unveränderter Zelloptimierung. Maßstab für die Bestätigung gegenüber
der Referenz sind mindestens 0,01 Nats auf den vier bekannten
Prüfbüchern des Quellenvergleichs sowie dieselbe Richtung auf
mindestens sechs der acht Graphen und drei Büchern. Die zweite
Kontrolle gilt nur, wenn sie sich von den beiden anderen Bedingungen
unterscheidet. Gruppenmittel einzelner Parameter allein belegen
keine verbesserte Kontextnutzung.
