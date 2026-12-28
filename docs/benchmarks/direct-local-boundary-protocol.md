# Welche Zustände braucht der nächste Satz beim Lernen?

Im [ersten Versuch](direct-local-context.md) half die gemeinsame Geschichte
während des Lernens. Hier trennen wir die beiden Eingriffe am Satzende
in der Ausbildung. Der Betrieb bleibt in allen Hauptbedingungen gleich.

## Eingriffe bei der Ausbildung

Wir übernehmen die Variante ohne Kenntnis der Hinweisposition
`75/50-carry-all-signed`. In 1.024 Epochen je vier gemischte Sätze,
zwölf Beobachtungen je Epoche, identische Gelegenheiten zur Kontaktbildung,
identische Reihenfolgen und Zeitpläne. Jede Epoche beginnt aus Ruhe.
Allein an den drei inneren Satzgrenzen ändern wir den Zustand.

| Variante | Behandlung vor dem nächsten Satz |
|---|---|
| full | Alles bleibt erhalten |
| activity | Nur die schnellen Synapsenspuren einschließlich Schreibdepression löschen |
| trace | Zellaktivität, ausstehende Impulse und lokale Detektorgeschichte zurücksetzen, Spuren behalten |
| reset | Vollständiger Neustart wie bisher |
| erase | Wie activity, zusätzlich nach jedem einzelnen Tick die schnellen Spuren löschen |

Die vier ersten Bedingungen ergeben einen gekreuzten Versuch.
`erase` prüft zusätzlich die Wirkung der Spuren innerhalb eines
Satzes. Die Variante `trace` isoliert eine Gruppe von Zuständen.
Die reine Wirkung einer einzelnen Zellgröße bleibt offen.

## Prüfung und Kriterien

20 unbenutzte Grundgraphen 16052 bis 16071, beide Farbwörterbücher.
Ununterbrochene freie Ausgaben auf derselben zufälligen Mischung
wie im vorigen Versuch, je 64 Aufgaben mit 0, 1, 2 und 4 stillen
Schritten. Insgesamt 10.240 Aufgaben je Bedingung. Bei Gleichstand
scheitert auch der ungeprüfte Rest des Stroms. Zweite Sitzung pro
Modell mit Löschen aller schnellen Spuren nach jedem Tick im Betrieb.

Für die Vermutung, dass vor allem der Erhalt der Aktivität und ihrer
lokalen Vorgeschichte während der Ausbildung hilft, verlangen wir alle
folgenden Befunde im normalen Betrieb.

* full und activity gewinnen jeweils mindestens 512 Folgen gegenüber
  reset und liegen auf mindestens 14 von 20 Grundgraphen vorn.
* activity verliert höchstens 204 Treffer gegenüber full.
* trace allein erreicht weniger als die Hälfte des Zuwachses von
  full gegenüber reset.

Wir berichten außerdem die Differenz der Differenzen, frühe Punkte,
die Zahl vollkommen richtiger Grundgraphen, die tatsächlich geänderten
Entscheidungen und die Unterschiede der gewachsenen E- und I-Quellen.
Die Qualitätsgrenze bleibt bei 95 % vollständigen Folgen je Abstand.
Die Toleranz ist eine praktische Grenze für diesen Test. Sie belegt
keine statistische Äquivalenz. Ein Grundgraph mit beiden Wörterbüchern
bildet die Einheit für die Unsicherheit.
