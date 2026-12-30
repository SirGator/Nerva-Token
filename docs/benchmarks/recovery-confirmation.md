# Was bleibt nach dem Weiterlernen?

**Die frühere Zuordnung spart beim Wiederlernen Zeit. Der direkte
Transfer auf neue Namen bricht trotzdem zusammen.** Nach der zweiten
Aufgabe B löst kein Start auch nur eine vollständige Gruppe neuer
Regelfragen aus A. Nach kurzer erneuter Regelübung an anderen Namen
erreichen 23 von 24 Starts wieder die festgelegte Leistung. Bei
einer ungeübten Zuordnung erreichen sie 7 von 24.

[Hauptprotokoll][protocol] · [Zusatzprotokoll für Zellpaare][cells] ·
[Versuchsdateien und Befehle](recovery/confirmation/README.md) ·
[Prüfsummen](recovery/confirmation/SHA256SUMS)

## Was in diesem Versuch „richtig“ bedeutet

Eine Faktenfrage verlangt den festen Wert eines Namens. Eine Regelfrage
verlangt den Wert seiner aktuellen Kategorie. Dieselben Anfragen werden
in zwei Lernwelten mit gegensätzlichen Zuordnungen geprüft. Das Netz
muss selbst die Ziffer und den abschließenden Punkt erzeugen. Eine
vollständige Gruppe verlangt alle 16 Antworten zu einem Namenspaar,
einschließlich beider Welten und beider Bezugsnamen. Bei unbekannten
Namen werden 56 derartige Gruppen pro Start geprüft.

Die 24 unabhängigen Starts 18440 bis 18463 enthalten je zwei Welten
und 29 Lernzweige pro Welt. Die beiden Hauptvergleiche verwenden
jeweils 99.999 Ziehungen ganzer Startfamilien und zweiseitige
97,5-%-Intervalle. Weitere Intervalle sind deskriptiv mit 95 %, außer
den beiden vorab definierten Vergleichen des Zellversuchs.

![Erhalt und Zeitersparnis je Start](recovery/confirmation/figures/contrasts.svg)

## D1 · Erhalt

A erfüllt vor B in 17 von 24 Starts die gemeinsame Anforderung an
Fakten, Regeln und Regeln auf neuen Namen. 18 Starts lernen B.
13 erfüllen beide Erwerbskriterien, bei allen 13 geht der
Regeltransfer nach dem Verlustkriterium zurück. Von den 17 nach A
erfolgreichen Starts erfüllen **0 von 17** nach B zugleich den
Test für Regeltransfer und den Erwerb von B. Vorgegeben war eine
Mehrheit. Kein Start wurde wegen schwacher Leistung entfernt.

| Test von A | Nach A einzeln | Nach A Gruppen | Nach B einzeln | Nach B Gruppen | Von zuvor richtigen Einzelantworten erhalten |
|---|---:|---:|---:|---:|---:|
| Fakt | 91,4 % | 57,2 % | 45,3 % | 2,2 % | 45,8 % |
| Regel | 96,1 % | 67,8 % | 51,6 % | 0,0 % | 51,7 % |
| Regel auf neuen Namen | 96,1 % | 70,9 % | 51,9 % | 0,0 % | 52,0 % |
| Verweis auf neue Namen | 86,7 % | 16,4 % | 49,5 % | 0,0 % | 50,1 % |

Der letzte Wert pro Zeile bezieht sich nur auf die vor B richtigen
Fälle. Gleiche Eingaben ohne Gewichtsänderung reproduzieren das
Ausgangsergebnis. Der so kontrollierte Erhalt bekannter Regelfragen
liegt **5,9 Prozentpunkte über dem Faktenerhalt**. Das Intervall
reicht von +1,1 bis +10,8 Punkten. 19 Starts zeigen die positive,
fünf die umgekehrte Richtung. Die vorab gesetzte Relevanzgrenze
von zehn Punkten liegt im Intervall.

Nur bei gelerntem B beträgt die Differenz +7,2 Punkte [+2,0 bis
+12,3] über 18 Starts. Bei beiden Erwerbskriterien sind es +5,9
[−0,1 bis +12,1] über 13 Starts. Auf anfangs in beiden Aufgaben
richtigen Fragen bleiben +5,9 [+1,6 bis +10,3]. Bei höchstens
0,5 Punkten Unterschied im anfänglichen Abstand zur stärksten
falschen Ausgabe bleiben +3,1 [−3,7 bis +9,9]. Für **ganze
Gruppen** dreht sich die Differenz auf −3,3 Punkte [−6,5 bis
−0,9]. Bei einem Start fehlte die passende Ausgangsgruppe.

| Übergänge auf dem Test von A | Erhalten | Verloren | Neu richtig | Beide Male falsch |
|---|---:|---:|---:|---:|
| Fakten einzeln | 5.135 | 6.096 | 435 | 622 |
| Regeln einzeln | 6.119 | 5.687 | 219 | 263 |
| Regel auf neuen Namen einzeln | 10.763 | 9.909 | 389 | 443 |
| Fakten als Gruppe | 14 | 425 | 3 | 326 |
| Regeln als Gruppe | 0 | 521 | 0 | 247 |
| Regel auf neuen Namen als Gruppe | 0 | 953 | 0 | 391 |

Die Tabelle summiert Fallzahlen. Die Effekte mitteln die Rate pro
Start. Auch eine am Ende richtige Antwort kann zwischenzeitlich
verschwinden. Auf der separaten Validierung bleiben von den anfangs
richtigen neuen Regelfragen 51,4 % am Endpunkt richtig, aber nur
10,2 % an jedem Messpunkt während B. Bei den Fakten sind es 46,1 %
und 1,0 %. [Verlauf während B](recovery/confirmation/figures/retention.svg)

## D2 · Wie viel frühere Erfahrung hilft

Alle Zweige üben dieselbe Art von Regelfragen ohne Faktenziele.
Verglichen werden die alte und eine ungeübte Kategoriezuordnung
auf denselben acht bisher ungeübten Namen. Ein erfolgreiches
Zeitfenster verlangt zwei aufeinanderfolgende Messungen mit
mindestens 90 % Einzelantworten und 25 % vollständigen Gruppen
der Validierung. Die Wartezeit zählt bis zur ersten der beiden.
Ohne bestätigte Serie wird sie bei 9.216 Beispielen begrenzt.
Die letzte Messung nach 12.288 Beispielen kann die vorletzte
bestätigen.

| Vorgeschichte | Alte Zuordnung erreicht | Mittlere begrenzte Wartezeit | Ungeübte Zuordnung erreicht | Mittlere begrenzte Wartezeit | Differenz ungeübt − alt |
|---|---:|---:|---:|---:|---:|
| Frischer Start | 0/24 | 9.216 | 0/24 | 9.216 | 0 |
| Nur B | 1/24 | 9.216 | 0/24 | 9.216 | 0 |
| Andere Vorübung A′ und B | 11/24 | 7.456 | 10/24 | 8.128 | 672 |
| A und B | 23/24 | 2.056 | 7/24 | 8.320 | 6.264 |

Die Differenz zwischen den Vorteilen für AB und A′B beträgt
**5.592 Beispiele [3.408 bis 7.616]** zugunsten der spezifischen
Vorerfahrung. 20 Starts zeigen den Vorteil, drei einen Nachteil
und einer einen Gleichstand. Die Untergrenze liegt über den vorab
festgelegten 1.536 Beispielen. In den 13 Starts mit Erwerb beider
Aufgaben und Verlust des Transfers sind es 6.425 [4.283 bis 8.581].
Eine Schwelle nur für Einzelantworten ergibt 6.384 Beispiele,
eine nur für vollständige Gruppen 4.720. Gegenüber dem frischen
Netz beträgt die absolute begrenzte Ersparnis für die alte
Zuordnung 7.160 Beispiele. Weil kein frisches Netz das Kriterium
innerhalb der Serie erreicht, fehlt ein beobachteter Nenner für
die relative Ersparnis.

| Kurze Übung auf neuen Namen | Start Einzelfälle | Mittlere Fläche Einzelfälle | Mittlere Fläche Gruppen | Ende Einzelfälle | Ende Gruppen |
|---|---:|---:|---:|---:|---:|
| AB, alte Zuordnung | 51,5 % | 94,4 % | 59,0 % | 96,8 % | 71,9 % |
| AB, ungeübt | 43,8 % | 84,8 % | 12,9 % | 91,8 % | 31,4 % |
| A′B, alte Zuordnung | 43,9 % | 85,4 % | 20,2 % | 92,4 % | 39,6 % |
| A′B, ungeübt | 40,5 % | 84,4 % | 16,7 % | 92,5 % | 39,6 % |

Die Flächen sind zeitgewichtete Mittel der Validierung.
Nach Abzug der jeweiligen Startleistung bleibt für Einzelantworten
eine Differenz der Flächenzuwächse von +4,3 Punkten [−1,4 bis +10,1].
Für Gruppen, die in allen vier Bedingungen bei null beginnen,
bleiben +42,6 [+27,2 bis +57,5]. Nur drei Starts haben in beiden
Vorbehandlungen höchstens fünf Punkte Unterschied im anfänglichen
Einzelerfolg. Damit bleibt die Trennung von anfänglich besserem
Zugriff und schnellerem Neuerwerb offen.

Auf dem separaten Test der alten Regel erreicht die kurze Übung
der alten Zuordnung 96,6 % Einzelantworten und 69,3 % Gruppen.
Gleichzeitig sinkt B bei seinen neuen Regelfragen auf 60,4 % und
0,2 %. Nach kompletter erneuter A-Übung erreicht die alte Regel
97,1 % und 73,4 %, die entsprechende B-Aufgabe 52,0 % und 0 %.
Eine Fähigkeit lässt sich hier auf Kosten der anderen wieder
nutzbar machen.

[Einzelkurven](recovery/confirmation/figures/short-items.svg) ·
[Gruppenkurven](recovery/confirmation/figures/short-groups.svg) ·
[Lange Wiederübung](recovery/confirmation/figures/full.svg)

## Was gegen eine allgemeine Regelerhaltung spricht

Die erste Namensliste lässt teilweise eine Abkürzung über einen
Buchstaben zu. Bei den [ergänzenden Schreibweisen](recovery/spelling.md)
zeigt sich nach A ein starker Unterschied. Bei gleichem Anfang der
beiden Namen gelingen 90,1 % Einzelantworten und 17,7 % Gruppen.
Bei gleichem Ende sind es 93,1 % und 32,3 %, bei ganz getrennten
Buchstaben 98,3 % und 80,3 %.

Auf acht weiteren Namen mit doppeltem Buchstaben erreicht A 77,4 %
Einzelantworten und 0,2 % Gruppen. Nach B sind es 50,3 % und 0 %.
Die kurze Wiederübung mit der alten Zuordnung führt auf diesen
Namen zu 80,6 % und 0,9 %. Bei [gemischten Paaren](recovery/mixed-names.md)
aus regulären und verdoppelten Namen liegen die Endwerte nach
kurzer Wiederübung bei 82,9 % und 3,9 %. Kein Start erreicht auf
der eigenen gemischten Kurve das kombinierte Ziel dieser Übung.
Der Zeitvorteil D2 gilt damit für die vorab festgelegte
Namensverteilung. Er reicht für eine allgemeine Bindungsregel nicht aus.

## Hilfen, Störungen und Rücknahme

Die folgenden Eingriffe verwenden Kopien ohne neue Übungsziele.
Zuvor richtige und verlorene Antworten können dabei in
entgegengesetzte Richtungen wechseln. Für neue Regelfragen nach
B ergibt sich folgendes Bild.

| Eingriff an AB | Richtige Einzelantworten insgesamt | Anteil wieder richtiger zuvor verlorener Antworten |
|---|---:|---:|
| Unverändert | 51,9 % | 0,0 % |
| Passender Hinweis | 49,3 % | 16,0 % |
| Fremder Hinweis | 46,2 % | 28,7 % |
| Alte Gewichte aus A | 62,9 % | 58,4 % |
| Nur alte Gedächtnisparameter aus A | 52,3 % | 13,9 % |
| Alle vier Parametergruppen aus A | 96,1 % | 100,0 % |
| Rückkehr zur Kopie von AB | 51,9 % | 0,0 % |

Das vollständige Zurückspielen des früheren Zustands kontrolliert
den Versuchsaufbau. Es liefert Information von außen. Daraus folgt
keine eigenständige Rekonstruktion im veränderten Netz. Ein fremder
Hinweis rettet einige Antworten, obwohl die Gesamtleistung abnimmt.
Auch dies genügt nicht für die Diagnose eines reinen Zugriffsverlusts.

Vor B erhalten zufällige Sperren von 16, 32, 78 oder 156 Kontakten
91,9 %, 83,4 %, 65,9 % oder 46,7 % der zuvor richtigen neuen
Regelantworten. Beim gezielten Ausfall einer auf der Validierung
ausgewählten Zelle bleiben 19,1 % erhalten, bei der zugehörigen
Kontrolle 74,5 %. [Dosis vor B](recovery/confirmation/figures/dose-a.svg)
und [nach B](recovery/confirmation/figures/dose-ab.svg) enthalten
auch die zeitlichen Störungen.

## Zellpaare mit denselben Zielzellen

Im getrennt festgelegten Zusatzversuch zählen nur die 16 Starts
18448 bis 18463. Auf der Validierung wählen wir je Welt zwei
verschiedene innere Zellen gleicher Polarität nach ihrer relativen
Wirkung auf Regeln (`r`) und Fakten (`f`). Der Test sperrt je Ziel
genau einen Kontakt der jeweiligen Quelle. Über die 32 Welten sind
alle gewählten Paare erregend, keines hat eine leere Schnittmenge.
Im Mittel liegen 4,53 gemeinsame innere Ziele und 12,59 gemeinsame
Ausgänge vor. Die erneute Prüfung nach Freigabe ergibt genau die
ungestörten Antworten.

| Test nach A | Ungestört | Gemeinsame Ziele von r gesperrt | Gemeinsame Ziele von f gesperrt | Effekt in der vorhergesagten Richtung |
|---|---:|---:|---:|---:|
| Regel auf neuen Namen | 96,9 % | 57,3 % | 90,6 % | +33,3 Punkte [+17,6 bis +50,5] |
| Fakt | 91,6 % | 90,0 % | 46,1 % | +43,9 Punkte [+29,6 bis +58,9] |

Beide 97,5-%-Untergrenzen liegen über zehn Punkten. In 13 von 16
Starts sind beide Unterschiede positiv, in elf beide größer als zehn
Punkte. Das stützt eine **doppelte Dissoziation** für diese Auswahl.
Die Einheit bleibt der ganze Start. Die beiden Lernwelten suchen
ihre Zellen getrennt aus. Die Zellen liegen im gleichen Kern.

![Getrennte Wirkung an gleichen Kontaktzielen](recovery/confirmation/figures/cells.svg)

Bei Sperren nur der gemeinsamen inneren Kontakte gelingen auf
neuen Regelfragen 74,3 % (`r`) bzw. 96,8 % (`f`), bei Sperren nur
der gemeinsamen Ausgänge 86,9 % bzw. 91,8 %. Für Fakten ergeben
sich innen 90,6 % bzw. 73,4 % und außen 91,1 % bzw. 67,7 %.
Bei gemeinsamen Zielen nach B liegt die alte Regel bei 31,9 %
bzw. 43,8 %, die neue B-Regel bei 61,8 % bzw. 84,8 %.

Zielgleichheit kontrolliert mehrere Unterschiede, lässt aber die
Aktivität und die Kontaktgewichte der Quellen offen. Auf A beträgt
die entfernte Gewichtssumme im Mittel 1,106 bei `r` und 0,928 bei
`f`. Nach B sind es 0,991 und 0,827. Je Quelle bleiben im Mittel
12,56 und 11,56 weitere Kontakte unberührt. Die Eingriffe belegen
aufgabenspezifische Wirkungen in diesem Versuch. Ob eine räumliche
Aufteilung einen Vorteil bringt, braucht einen eigenen Vergleich.

## Verteilen oder blocken?

Die folgenden Zweige ersetzen ein Achtel der zweiten Übung durch
A. Verteilt und geblockt enthalten dieselben Beispiele mit gleichem
Abstand zur letzten A-Übung. Gegenüber reinem B ändert sich die
Zahl der B-Beispiele.

| Lernplan | A neue Regel einzeln | A Gruppen | B neue Regel einzeln | B Gruppen | Erwerb B | Transfer A und Erwerb B |
|---|---:|---:|---:|---:|---:|---:|
| Nur B nach A | 51,9 % | 0,0 % | 93,2 % | 41,8 % | 18/24 | 0/24 |
| A geblockt | 75,2 % | 2,8 % | 89,1 % | 19,1 % | 9/24 | 1/24 |
| A verteilt | 85,9 % | 10,9 % | 92,4 % | 30,8 % | 13/24 | 4/24 |

Verteilt gegenüber geblockt gewinnt A im Mittel 10,7 Punkte
[+6,6 bis +14,9] auf einzelnen neuen Regelfragen und 8,1 Punkte
[+2,7 bis +14,6] auf ganzen Gruppen. B gewinnt 3,3 und 11,7 Punkte.
Das seltene gemeinsame Erreichen beider Ziele und die niedrigere
B-Erwerbsrate gegenüber reinem B begrenzen die Aussage.

## Aufwand und Reproduktion

Die [acht Datenblöcke](recovery/confirmation/README.md) enthalten
1.392 Trainingszweige und 23.664 geprüfte Modellzustände, davon
9.792 am verdichteten Zeitraster. Die unabhängige Auswertung hat
die Hauptwerte aller 24 Starts aus den Rohantworten bestätigt.
Die [Zustandsprüfung](recovery/confirmation/grid.jsonl) legt je
Dreierblock die Kennung der Binärdatei und die Prüfsumme über
die Modellzustände ab. Drei Ergänzungen erläutern die
[Zeitmessung](recovery-speed.md), den [Einzelfall](recovery-case.md)
und die [Wechsel im Ausgangssignal](recovery/output.md).

Die Abrechnung umfasst 4.915.200 Lernschritte mit 117.964.800
Beispielen über beide Welten und alle Zweige. Die erfassten
95.184 Prozessaufrufe einschließlich Diagnosen liefern 104.515.584
Antworten. Sie benötigen 81.607 CPU-Sekunden zusammen und maximal
250.548 KiB pro Prozess. Parallele Laufzeit und diese Summe sind
verschiedene Größen.

~~~sh
p=docs/benchmarks/recovery/confirmation
tools=docs/benchmarks/tools
(cd "$p" && sha256sum --check SHA256SUMS)
python3 -I -S -B "$tools/recovery_raw_audit.py" "$p"
python3 -B "$tools/recovery_results.py" "$p" --raw "$p"
python3 -B "$tools/recovery_results.py" "$p" --table transitions
python3 -B "$tools/recovery_rehearsal.py" "$p"
python3 -B "$tools/recovery_cell_details.py" "$p"
python3 -B "$tools/recovery_budget.py" "$p"
~~~

**Entscheidung.** Der frühe Transfer hängt hier von der
Namensstruktur ab. Die ungestörte Anwendung der alten Regel geht
nach B verloren. Spezifische Vorerfahrung bleibt nutzbar und
verkürzt die gemessene Wiederübung. Welcher Anteil auf veränderten
Zugriff und welcher auf veränderte Lernstruktur zurückgeht, kann
dieser Versuch nicht trennen. Ein vollständiger Verlust erlernter
Zusammenhänge ist damit nicht belegt.

[protocol]: https://github.com/SirGator/NERVA/blob/cb08b836446dbd4e7de68e78c8d5e5dec7aa6064/docs/research/retention-protocol.md
[cells]: https://github.com/SirGator/NERVA/blob/a6a5020705f357abb851032e4cc425f475f42769/docs/research/retention-cells-protocol.md
