# Verbessert ein zweiter Zellzustand die zeitversetzte Ausgabe?

Der [direkte Graph](dialog-year-copy.md) erzeugt 206 von 220 neuen
vierstelligen Zahlen am Ende der Eingabe richtig. Nach einem Satz
und einer kurzen Frage sind es 164, mit zwei weiteren Sätzen 25.
Vor dem nächsten Lauf halten wir die Kriterien für einen Vergleich
mit dem [langsamen Zustand](../neural-dialog.md) fest.

## Vergleich

Für konstante Zellparameter und Stromfolge z gilt pro internem Schritt
`s' = ρ s + β z`. Der Kandidat für die neue Aktivität enthält mit
`κ s'` einen zusätzlichen Term im Argument von `tanh`. Alle drei
Parameter werden gemeinsam für die Zellen über den Antwortverlust
in allen drei Trainingsphasen mitgelernt. Positive bzw. negative
Kopplung ist eine **Initialisierung**. Das Vorzeichen kann sich
während des Trainings ändern. Die diskreten lokalen Schreibereignisse
bleiben aktiv. Änderungen der Erregung können ihrerseits spätere
Ströme und Schreibzeitpunkte verändern.

| Lauf | Startwerte für ρ, β, κ |
|---|---|
| `control` | Kein langsamer Zustand |
| `positive` | 0,95 / 0,05 / 0,75 |
| `negative` | 0,95 / 0,05 / −0,75 |

Alle Graphen nutzen Startwert 16461 und dieselben 3.520 Fragen zu
880 Jahren über 48 Epochen im gemischten Plan. Erwartet werden
5.280 Updates, 3.886.080 Übergänge und 844.800 Zielentscheidungen.
Je Token laufen drei Schritte. Der bisherige [gemischte Lauf](dialog-year-order.md)
dient zusätzlich als Prüfung auf unveränderte Ausführung der Kontrolle.
Wir berichten den Datei-Hash, Training und Generierung sowie den
Verlauf der drei Zellparameter. Unter den beiden Vorzeichen findet
eine explorative Suche statt. Ein positives Ergebnis erfordert
Wiederholungen mit neuen Startgraphen.

## Vorab festgelegte Auswertung

Primär zählen auf den 220 zurückgehaltenen Zahlen vollständige
richtige Antworten inklusive Stopp im Rahmen `question`. Ein
Kandidat soll mindestens elf Paare aus Frage und Antwort mehr
lösen als die Kontrolle und bei `end` mindestens 198 erreichen.
Für einen Hinweis auf Übertragbarkeit in die längere Form muss er
zusätzlich in `long` mindestens elf weitere Zahlen korrekt erzeugen.
Das Vergleichsniveau der direkten Ausgabe darf dabei nicht
unterschritten werden. Alle sechs Formulierungen sowie vier
Kontrollen auf bekannten Zahlen werden ausgewertet.

Die Zahlen sind für diese Trainingsdatei neu. Wiederholte Versuche
auf dem gleichen Panel dienen der Entwicklung. Die künstlichen
Sätze erlauben keine Aussage über die Qualität bei offenen Fragen
und enthalten kein mehrdeutiges Jahr.

~~~sh
tool=docs/benchmarks/tools/dialog_year_copy.py
for order in control positive negative
do
  case "$order" in
    control) set -- ;;
    positive) set -- --slow-state 0.95 0.05 0.75 ;;
    negative) set -- --slow-state 0.95 0.05 -0.75 ;;
  esac
  python3 -B "$tool" "/tmp/slow-$order.json.gz" --device 0 \
    --train "/tmp/slow-$order" --variant mixed --epochs 48 "$@"
done
~~~
