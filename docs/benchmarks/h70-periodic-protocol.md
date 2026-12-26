# H70-K · Zusatzversuch zur Übertragung auf periodische Ablenkung

Der [Hauptversuch](h70-diversity-protocol.md) ist bereits ausgewertet.
Bei 64 periodischen Schlüsseltokens erreichte der durchgehende Lauf
mit D216 nur 1,90 % vollständige Änderungsfälle. Dieser Befund hat den
Zusatzversuch motiviert. Wir legen das folgende Design vor seiner
Messung fest. Die ursprünglichen Kriterien bleiben unverändert.

## Kann das Training mit anderen Perioden helfen?

Wir verwenden ausschließlich LiveOpen. Bei gleichem Budget ersetzen
wir 20 der 216 gemischten Trainingsfolgen durch periodische Folgen.
Für vier Schlüssel gibt es 24 Viererpermutationen, also sechs
Reihenfolgen, wenn man zyklische Verschiebungen zusammenfasst. Jede
periodische Folge wiederholt eine feste Viererpermutation 16-mal.
Der Test benutzt alle vier Rotationen der Grundfolge 3, 5, 4, 6.
Damit hat er eine andere Reihenfolge als der Belastungstest in K.

| Kopf | Gemischte Folgen | Periodische Folgen |
|---|---:|---|
| Random | 216 | Keine, entspricht D216 |
| Other | 196 | Alle 20 außer der Testreihenfolge und ihren Rotationen |
| Seen | 196 | Alle 20 außer der aufsteigenden Reihenfolge und ihren Rotationen |

Seen ist eine Diagnose mit bekannter periodischer Testfolge. Neue
Belegungen und Präsentationsreihenfolgen bleiben bei allen Köpfen
gleich. Wir verwenden die drei D216-Pläne mit derselben Mischung der
216 Indizes aus K. Für Other und Seen ersetzen wir die letzten 20
Indizes der jeweiligen Vorratsliste vor der Zuteilung. Die ersten
vier Ersatzplätze enthalten bei Other die Rotationen von 3, 4, 5, 6
und bei Seen die Rotationen von 3, 5, 4, 6. Die übrigen 16 Plätze
sind identisch. Jede Trainingsfolge kommt pro Plan genau einmal vor.
Datenmenge, Gewichtung, Schreibregel und Abfrage bleiben unverändert.

Wir verwenden zehn neue Graphen (2601–2610), 16 neue gemischte
Füllfolgen (2701–2716) und die vier genannten periodischen Folgen
(2801–2804). Jeder Kopf beantwortet alle Abfragen. Die
[Erfolgsmetrik aus K](h70-diversity-protocol.md) verlangt wieder
zwölf richtige Antworten pro vollständigem Änderungsfall.

## Entscheidung

Wir mitteln pro Graph und Testmenge über Füllfolgen und drei
Trainingspläne. Other muss bei 64 periodischen Tokens mindestens
fünf Prozentpunkte mehr vollständige Fälle als Random erzielen.
Bei den gemischten Folgen darf der Rückstand bei jeder Länge
(0, 16, 64) höchstens drei Punkte betragen. Mindestens acht der
zehn Graphen müssen alle Bedingungen erfüllen. Seen dient der
Einordnung und hat keine eigene Schwelle. Wir untersuchen nur
Perioden der Länge vier und eine neue zyklische Testreihenfolge.
