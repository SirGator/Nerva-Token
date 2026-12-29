# Prüfplan für sehr ähnliche Namen und fehlende Hinweise

**Frage.** Behält ein Graph nach einer Definition die Zuordnung zum
richtigen Namen, selbst wenn eine Anfrage nur eine Silbe verändert?
Bei einer ersten Untersuchung mit Start 16530 und 32 Verschmelzungen
gelangen nach Übung einzelner Aussagen alle 24 positiven Antworten,
264 Abweisungen und 144 Abweisungen mit nur einer veränderten Silbe.
Ohne vorangehende Aussage fehlte das vereinbarte `?.` in 12 von 12
Fällen. Dies sind Entwicklungsbeobachtungen.

**Anregung aus der Biologie.** In einer Gedächtnisstudie verglichen
[Bakker et al. (2008)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2829853/)
Wiederholungen, ähnliche Bilder und neue Bilder. Die Gruppen sind eine
Vorlage für die Unterscheidung zwischen Wiederholung und ähnlicher
Ablenkung. Die folgenden Tests messen Verhalten eines Graphen. Aus der
Bildgebungsstudie folgt keine konkrete Lernregel für NERVA.

## Lernbedingungen

20 neue Starts 16748–16767. Dieselben 24 Lernnamen und Tierarten wie
im [Zaluko-Versuch](dialog-words-zaluko-protocol.md), sechs Silben und
drei verschiedene Silben je Name. Jeder Start permutiert drei Silben und
initialisiert die Verbindungen neu. Die Einzelaussage wechselt zwischen
Wolf und Rabe. Gefragt wird nach dem genannten oder einem anderen Namen.
Alle drei vollständigen Ziele `4.`, `2.` und `?.` kommen gleich häufig vor.

* **Teile** übt 4.416 Updates zu 24 Beispielen bei einem Reiztakt und zwei
  weiteren Takten vor der Entscheidung. Die 32 häufigen Verschmelzungen
  werden ausschließlich auf den 1.152 verschiedenen Übungstexten gelernt.
* **Zeichen** übt dieselben Beispiele in derselben Reihenfolge mit
  identischem Anfangsgraphen. 32 zusätzliche Basisports ohne Eingabereiz
  gleichen die Neuronen- und Synapsenzahl an. Jedes Grundzeichen behält
  seine ID. Die Häufigkeit der aktiven Ports und die Rechendauer ändern
  sich durch die Zerlegung. Alle Ports nehmen an der Ausgabe teil.
* **Ohne Hinweis** übt wie Teile. Pro Batch entfällt in genau einem von
  acht Fällen mit fremdem Namen die einleitende Aussage. Die Frage und
  das Ziel bleiben gleich. Ein vollständig fehlender Kontext wird damit
  bei vorher bekannten Namen geübt. Der Wortschatz bleibt identisch.
* **Entwicklung** verwendet die Beispiele von Ohne Hinweis mit
  zusätzlicher struktureller und lokaler Plastizität im dreiphasigen
  Training. Die übrigen Bedingungen halten den Graphen strukturell fest.

Jeder Graph startet mit 68 festen Rezeptoren, 32 inneren und 68
Ausgabeneuronen und 3.852 Synapsen. Aktive synaptische Spuren und
gemeinsam optimierte Zellen. Keine externe Ausgabematrix. Die gemessene
Antwort umfasst zwei frei erzeugte Tokens. Auch ein falscher Punkt
macht den Fall falsch. Wir testen den letzten Stand jedes Graphen.

## Vorab festgelegte Auswertung

Von allen 120 geordneten Dreierfolgen bleiben je Start 96 ungeübt.
Die zwölf bislang untersuchten Namen bleiben als Kontrollgruppe erhalten.
**84 weitere Namen** dienen erstmals als definierte Namen für die
Hauptprüfung. Einige kamen in der Entwicklung als ähnliche Falschfragen
vor. Kein Testname kommt im Training vor.

Nach jeder der beiden Definitionen werden alle 96 Namen einzeln
abgefragt. Vollständig bedeutet bei einem Namen alle 192 Antworten
richtig, einschließlich 190 Zurückweisungen. Wir zählen auch Abweisungen
je veränderter Silbe und die
[Selektivität der Zuordnung](https://github.com/SirGator/NERVA_Math/blob/main/docs/context-binding.md).
Eine unbeantwortbare Frage ohne Einleitung wird separat bewertet. Das
Zeichen `?.` ist hier eine geübte Konvention. Für eine unbekannte
Eigenschaft allein existiert kein bestimmbares sachliches Ziel.

**Primär** vergleichen wir Teile mit Zeichen. Gefordert sind mindestens
336 zusätzliche vollständige Namen von 1.680 und ein Vorteil in
mindestens 14 der 20 Starts. Als zuverlässig bezeichnen wir einen
Zustand erst ab mindestens 75 von 84 vollständigen Namen in wenigstens
16 Starts. Die 192 Antworten sind keine unabhängigen Wiederholungen.

**Sekundär** prüfen wir, ob Ohne Hinweis gegenüber Teile bei mindestens
14 Starts und insgesamt mindestens 336 weiteren unbeantwortbaren Fragen
korrekt reagiert, bei höchstens 84 verlorenen vollständigen Namen.
Der Vergleich von Entwicklung mit Ohne Hinweis ist explorativ. Wir
berichten alle Bedingungen einschließlich schlechterer Ergebnisse und
des Aufwands. Ein positiver Befund betrifft genau diese Satzschablone.

## Reproduktion

Der [Versuchscode](tools/dialog_word_foils.py) rekonstruiert die
[Wortteile](tools/dialog_plain_lexicon.py) unabhängig aus genau den
ausgewählten Trainingsbeispielen. Vor der Bewertung vergleicht er
Portreihenfolge, tatsächliche Verwendung und Zahl der überwachten
Übergänge mit der Rust-Ausgabe. Für die Bedingung Zeichen bleiben
32 zusätzliche Unicode-Zeichen ausschließlich zur Angleichung der
Graphgröße im Alphabet. Sie stehen weder in Fragen noch in Zielen.
Die Ausgabe hat in allen vier Fällen 68 uneingeschränkte Möglichkeiten.

~~~sh
cargo build --release --locked --example neural_dialog --features checkpoint
ziel=$(mktemp -d)
python3 -B docs/benchmarks/tools/dialog_word_foils.py "$ziel/foils.json.gz" \
  --binary target/release/examples/neural_dialog --train "$ziel/train" --jobs 6
~~~
