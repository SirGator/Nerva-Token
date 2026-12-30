# Wirkt ein langsamer Zellzustand bei getrennten Wiederholungen?

Nach dem [direkten Übungsvergleich](dialog-words-serial-contrast.md)
bleibt ABA trotz besserer Werte selten richtig. Bei der Suche nach
einer zweiten Zeitskala orientieren wir uns an
[Ulanovsky et al.](https://pubmed.ncbi.nlm.nih.gov/15548659/).
Die Autoren untersuchten reizspezifische Anpassung im auditorischen
Kortex von Katzen. Das motiviert die Unterscheidung mehrerer
Zeitskalen. Die folgenden Parameter und die Aufgabe sind eigene
Modellannahmen.

## Vor dem Versuch

Wir verwenden unverändert die 144.000 Präsentationen des Plans
`outer` auf den sechs bekannten Startwerten. Der bisherige Ablauf
ist die archivierte Referenz. Wir kreuzen zwei bereits vorhandene
Einstellungen des [neuronalen Modells](../neural-dialog.md#langsamer-zustand-einer-zelle).

* Kein zweiter Zustand, oder Start mit Retention 0,95, Gewinn 0,05
  und Kopplung −0,75 bzw. +0,75. Die drei Parameter dürfen lernen.
  Negative Kopplung kann wiederholtem gleichgerichtetem Strom
  entgegenwirken. Da die Zustände bei jedem Takt entstehen, kann
  bereits die erste Reaktion anders ausfallen.
* Keine Rückverbindung zum Eingang oder vier aus dem Kern je
  Eingabezelle. Für die elf Eingänge werden 44 vorhandene Kontakte
  aus dem inneren Budget umverteilt. Damit ändert sich die anfängliche
  Verschaltung bei gleicher Gesamtzahl. Ein reiner Effekt der
  Rückrichtung lässt sich daraus allein nicht bestimmen.

Primär soll die anfangs negative Kopplung **ohne** Rückverbindungen
mindestens 36 weitere vollständig richtige ABA-Antworten gegenüber
dem bisherigen Graphen ermöglichen und bei mindestens vier der
sechs Starts besser sein. Sie darf höchstens neun richtige Antworten
je benachbartem Wiederholungstyp und drei vollständige neue Mengen
verlieren. Wir verwenden dafür die [gleichen Grenzen](dialog-words-serial-contrast-protocol.md).
Sekundär vergleichen wir die positive Anfangskopplung sowie alle drei
Varianten mit den Rückverbindungen. Wir prüfen die Entwicklung der
Kopplung und für alle die bisherigen [Gesamtkriterien](dialog-words-serial-onset-protocol.md#entscheidung).
Noch kein Test an unabhängigen Startwerten.
