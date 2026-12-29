# Reicht der Fehler der Antwort bis zum Eingabereiz zurück?

Bei den vollständigen Absätzen ist der Gradient am letzten
vertauschten Ziffernreiz beim reinen Absatztraining meist klein.
Beim reinen Kopiermodell wachsen einzelne Gradienten auf langen
Absätzen über den FP32-Bereich hinaus. **Beide Modelle ändern
bei keinem der 45 Paare ihre freie Antwort auf den Absatz.**
Weder die bloße Existenz eines Gradienten noch seine Größe
belegt funktionale Kontextnutzung.

Dies ist eine explorative Diagnose nach dem [Zifferntausch](german-swap.md).
Die künstlichen Zahlen dienen der Messung. Die übrigen Texte sind
den dort beschriebenen [GermanQuAD-Entwicklungsfragen](german-swap-protocol.md)
entnommen. Es gibt keine zusätzlichen Updates. Die Parameter der
vier Graphen bleiben unverändert.

## Was wird verglichen?

An jedem der 1.440 ursprünglichen Eingabeverläufe wird nach dem
korrekten gemeinsamen Antwortanfang `19` der Fehler für Ziffer 3
zurückgerechnet. Der Vergleich variiert an **allen** Fundstellen
die Reizstärke in Richtung der vertauschten Ziffern. Ein Anteil null
ist die aktuelle Eingabe, eins wäre die andere Eingabe. Wir summieren
die Ableitungen über die geänderten Reize und mitteln die beiden
Richtungen. Positiv heißt, dass ein kleiner Schritt zum anderen Text
im Mittel den Verlust zum bisherigen Ziel erhöht.

Bei einem vollständigen Wechsel kann derselbe mittlere Verlustanstieg
direkt aus den beiden gerichteten Logit-Abständen berechnet werden.
Dabei kürzen sich die Normalisierungsterme heraus.
[Beweis und Gegenbeispiel in Lean](https://github.com/SirGator/NERVA_Math/blob/main/docs/paired-sensitivity.md)
zeigen, warum selbst bei glatten Funktionen und beschränkten Logits
die lokale Ableitung keine Garantie für diese endliche Änderung gibt.
Der direkte Graph kann außerdem die diskreten Freigabezeitpunkte
und damit den Berechnungsweg wechseln.

## Ergebnisse auf vollständigen Absätzen

| Modell | Letzte Ziffer bis Entscheidung in Tokens | Betrag am letzten geänderten Port | Lokaler Betrag des Paars | Tatsächlicher Betrag des Paars | Gleiches Vorzeichen |
|---|---:|---:|---:|---:|---:|
| [Nur Kopieren](german-sensitivity/order-mixed.json.gz) |220|0,02351|4,89 × 10¹²|0,01542|24/45|
| [Nur Absätze](german-sensitivity/adam.json.gz) |142|0,000035|0,00047|0,00014|14/25|
| [Gemischte Übungen](german-sensitivity/lessons-mixed.json.gz) |142|0,07859|0,54316|0,01425|15/44|
| [Gestufte Übungen](german-sensitivity/lessons-staged.json.gz) |142|0,00127|17,635|0,01268|20/43|

Die ersten zwei Messspalten sind Mediane über die 90 Richtungen.
Der Abstand zählt alle nachfolgenden Eingabeereignisse bis zur
Entscheidung einschließlich Antwortmarke und beider vorgegebener
Ziffern. Der Portwert ist die Ableitung `wechsel` am letzten
Ziffernreiz. Die nächsten zwei Spalten sind Mediane über 45 Paare.
Im Absatz gibt es im Median fünf erwähnte Jahreszahlen. Beiträge
früherer Fundstellen können die lokale Summe dominieren.
Für die Vorzeichenstatistik werden Beträge bis 0,0001 in mindestens
einer der zwei Messungen ausgenommen. Der Nenner macht das sichtbar.

Auch bei kurzen Texten ist Vorsicht angebracht. Am Ende der kurzen
Kopieraufgabe löst das Kopiernetz 42 Paare mit beiden Zahlen
vollständig. Der tatsächliche Abstand wächst in allen 45 Paaren
in der richtigen Richtung, die Ableitung zeigt dies bei 34 Paaren.
Bei `reader` mit einem kurzen Satz und echter Entwicklungsfrage
gibt das gemischte Netz bei allen 45 Paaren ein positives lokales
Signal. Die tatsächliche Änderung fällt nur 16-mal positiv aus.
Kein Paar gelingt vollständig.

## Numerische Kontrolle

Beim Kopiermodell brach der erste FP32-Diagnoselauf bei Eingabe
24 nach 23 vollständigen Zeilen mit einer nicht endlichen Ableitung
ab. Der [Messmodus](../neural-dialog.md) rechnet seitdem die laufenden
Gradienten bei Bedarf mit einem gemeinsamen Faktor 2⁶⁰ in kleinere
Einheiten um. Die Werte werden bei der Ausgabe in FP64 zurückgerechnet.
Das betrifft ausschließlich die Analyse eines einzelnen Ziels.
Die 23 vollständigen Zeilen und die 1.080 Zeilen der drei anderen
Netze stimmen byteweise mit der bisherigen Berechnung überein.

Die vier größten problematischen Fälle betreffen drei unterschiedliche
Absätze des Kopiermodells. In vier der 90 Richtungen übersteigt
mindestens eine Zustandsgradientennorm das größte endliche FP32-Skalar.
Der größte Wert der Spurennorm liegt bei 1,37 × 10⁴⁵.
Eine Vektornorm allein sagt noch nicht, dass ihr größtes Element
dieselbe Grenze überschreitet. Die größte einzelne gemessene
Amplitudenableitung liegt bei 1,80 × 10⁴³. Das sind Gradienten
unter festgehaltenen Schaltentscheidungen auf synthetisch veränderten
Absätzen. Daraus folgt kein Überlauf der trainierten Gewichte und
auch kein Nachweis über den Verlauf des damaligen Trainings.

Die [Porttests](../../src/model/neural_token/sensitivity_tests.rs)
prüfen 60 zentrale Differenzen bei ein, drei und sechs Schritten
mit und ohne langsamen Zustand, wobei die Schreibstärke null ist.
Ein zweiter Test prüft bei aktiven Spuren den gleichen Verlust,
gleiche Aktivität und gleiche Spuren wie die normale Inferenz.
Der Rückwärtstest im [Trainingsmodul](../../src/model/fast_training.rs)
erzwingt eine Änderung der Einheiten während des Rückwärtslaufs
und vergleicht jeden beobachteten Eintrag. Der
[Auswerter](tools/german_sensitivity.py) prüft in allen 1.440 Fällen
die NLL gegen die separat ausgeführte Vorwärtsrechnung aus dem
[Zifferntausch](german-swap.md) mit absoluter Toleranz 0,00002.

## Laufzeit und Reproduktion

| Modell | CPU-Lauf, verstrichene Sekunden | Max. RSS KiB |
|---|---:|---:|
| Nur Kopieren |143,29|192280|
| Nur Absätze |169,10|200528|
| Gemischte Übungen |161,34|190588|
| Gestufte Übungen |168,52|199816|

Alle vier Prozesse liefen gleichzeitig mit je einem CPU-Kern.
Die ursprünglichen vollständigen Kontrollläufe ohne Skalierung
benötigten für die letzten drei Zeilen 169,33, 161,23 und 166,57
Sekunden. Zum abgebrochenen Lauf liegt keine abgeschlossene
Prozessmessung vor. Die folgenden Befehle werten die Archive aus.

~~~sh
cd docs/benchmarks
for f in german-sensitivity/*.json.gz
do
  python3 -B tools/german_sensitivity.py "$f" "german-swap/$(basename "$f")"
done
~~~

Für eine eigene Messung unter demselben Namen müssen die
Prüfsummen des Graphen zum Vergleichsarchiv passen. Vom Stamm
des Token-Repositories aus geht das für den gemischten Lauf so.

~~~sh
"$GERMANQUAD/.venv/bin/python" -B docs/benchmarks/tools/german_sensitivity.py \
  /tmp/mixed-grad.json.gz docs/benchmarks/german-swap/lessons-mixed.json.gz \
  --data "$GERMANQUAD" --checkpoint "$YEARS"/lessons-mixed/16*.nvt
~~~
