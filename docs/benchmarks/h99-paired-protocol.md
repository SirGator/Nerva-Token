# H99 · Wiederholung des H97-Paarverlusts mit graphintegrierter Ausgabe

Nach dem [H99-Grundversuch](h99-protocol.md) übertragen wir
den [H97-Zusatzverlust](h97-paired-protocol.md) auf alle drei
Ausgabearten. Bei A trainiert der Kopf gemeinsam mit dem Graphen.
Bei B und C bleiben Auslese und Bias fest. Die Paargradienten
erreichen in allen Armen Einbettungen, Kanten und Zellparameter.

Wir wählen vor diesen Läufen Paargewicht 16 und Temperatur 0,1.
In H97 erzielten Gewicht 16 und 64 jeweils zehn vollständige Paare
in drei Netzen. Gewicht 16 hatte die niedrigere Gesamt-NLL.
Das Modell verwendet vier Geschichten je Update, 1.024 Updates
und die drei Seeds 13501–13503 bei 1.000 Zellen. Graph,
Schreibregel, Codes, Kopfinitialisierungen und Datenreihenfolge
entsprechen den Armen A, B und C des Grundversuchs. Der Zusatz
erfordert 76 Präfixtokens pro Update. Je Lauf entstehen
90.112 reguläre Zielübergänge und 77.824 zusätzliche
Präfixtokens. Alle drei Varianten haben damit dasselbe
Daten- und Präfixbudget.

Gegenstand der Auswertung bleiben Gesamt- und Verb-NLL,
vollständige Paare und freie Fortsetzungen. Die Änderung
gegenüber dem jeweiligen Lauf mit einfachem Sprachverlust ist
ein nachträglicher Vergleich mit den bereits erhobenen Daten.
Als Ziel gelten je Seed vier zusätzliche vollständige
Testpaare bei höchstens 0,03 Nats je Ziel zusätzlichem
Gesamtverlust. A ist eine direkte Wiederholung des H97-Arms
mit Paargewicht 16 und zusätzlicher freier Ausgabeprüfung.
