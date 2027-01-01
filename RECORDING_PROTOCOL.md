# Own-corpus recording protocol

Parameters (durations, number of prompts, devices) are set in `config.yaml` under `own_corpus`.

**Two corpora.** The first corpus (`spk01`, 6-digit strings, `data/raw/own/`) is closed
(`own_corpus.closed: true`) and stays unchanged. New recordings go to the series `multi1`
(`data/raw/own_multi1/`, own index); its protocol is in ["Seria multi1"](#seria-multi1). The sections
from "Sessions" to "Live test 2" describe how the first corpus was recorded.

## Consent
- Every speaker is an adult and signs a written consent form before recording (template: [`docs/consent_form.md`](docs/consent_form.md), Polish; purpose: thesis research; voice data is a GDPR special category; raw audio stays local; withdrawal possible at any time, which deletes the speaker's data as listed in "Usuwanie danych").
- The signed form is stored on paper or offline, never in the repository. It is linked to the speaker only through a private key sheet (name ↔ `spkNN`) kept outside the repository.
- The recorder refuses to run without `--consent`.

## Sessions
- At least 2 sessions per speaker (`--session 1`, `--session 2`). First corpus: on different days. Series `multi1`: the same day is allowed with a break of at least 3 hours and taking the seat at the microphone again.
- Quiet room, same microphone for the whole session; the device label goes to `--device`.
- Language: Polish. Distance to the microphone about 20–30 cm.

## Per session
1. Free speech (enrollment material): talk freely, for example describe your day or a picture. Do not read.
2. Random digit strings: read each displayed string aloud as separate digits in Polish. Prompts are seeded per speaker and session, so they differ between sessions.
3. After each clip: Enter keeps it, `r` re-records, `s` skips.

## Command
```
python -m src.data.record --speaker spk01 --session 1 --device laptop_mic --consent
python -m src.data.own          # validate index, write manifest, warn if < 2 sessions
```

## Replay recordings (stage 5)
Replays are bona fide clips of a session played back through a loudspeaker and re-recorded with the system microphone. Devices and distances are listed in `config.yaml` under `own_corpus.replay`.
- Playback devices: Bluetooth speaker (`bt_speaker`), phone (`phone`), tablet (`tablet`). The laptop's own speaker is not used: it shares one case with the system microphone, so the distance cannot be set and it is not a realistic attack.
- **The playback device is never the same device as the system microphone.**
- Two distances between the playback device and the system microphone: `own_corpus.replay.distances_cm` (20 cm and 100 cm).
- Fixed volume: set the OS / device volume once per device and keep it for all sessions; digital gain is `own_corpus.replay.playback_gain`. Note the volume level next to the private key sheet.
- **Same day, same room:** replays of session N are recorded on the same day and in the same room as session N. Otherwise the detector learns the day or room instead of the playback.
- **Every device in every session:** record each playback device (at both distances) in each session. The unseen-device split keeps a replay only when its device fold matches its source session fold, so a device missing from a session makes that split drop replays.
- BT speaker, **first corpus only**: it was connected to the computer, and the script played each clip through the default audio output while recording. In the series `multi1` the speaker is connected to the phone and played by hand (["Odtworzenia"](#odtworzenia)).
- Phone and tablet (`--manual`): copy the session clips to the device beforehand (local transfer only, delete them from the device afterwards). For each clip the script waits for Enter, starts recording, and you play the named clip.
- **Check the first clip:** after the first clip of each device, listen to the recording (`afplay data/raw/own/<speaker_id>/s<session>/replay_<device>_<distance>_01.wav`) before recording further: stop the script with Ctrl+C after the first clip is saved, listen, then rerun the same command (it records only the missing clips).
- Keys as for live recording: Enter keeps, `r` re-records, `s` skips. A rerun with the same device and distance records only the missing clips.
- Consent: the speaker's consent form also covers the replay recordings of their clips; withdrawal deletes them together with the bona fide clips.

```
python -m src.data.record_replay --speaker spk01 --session 1 --device bt_speaker --distance 20
python -m src.data.record_replay --speaker spk01 --session 1 --device bt_speaker --distance 100
python -m src.data.record_replay --speaker spk01 --session 1 --device phone --distance 20 --manual
python -m src.data.record_replay --speaker spk01 --session 1 --device tablet --distance 20 --manual
python -m src.data.own          # validate index
```

## Storage
- Audio: `data/raw/own/<speaker_id>/s<session>/<kind>_<nn>.wav` (gitignored).
- Index: `data/raw/own/recordings.csv` (speaker_id, session, date, kind, prompt, device, path).
- Replays: `data/raw/own/<speaker_id>/s<session>/replay_<device>_<distance>_<nn>.wav`; index rows with `kind=replay`, `device` = playback device, `distance` (cm) and `source_clip` (index path of the played clip).

## Live test 2 (API z włączonym CM)
Cel: test akceptacyjny prototypu z włączonym detektorem odtworzeń (`api.replay.enabled: true`, model `results/replay/own_spk01_ctrl_hp_noc0_seed1234`, detektor `gmm`, próg dev z `metrics.json`). Wynik nie zastępuje ewaluacji offline.

Przygotowanie:
- To samo pomieszczenie i ten sam mikrofon (`laptop_mic`, wbudowany mikrofon laptopa) co w korpusie; wejście audio macOS ustawione na mikrofon wbudowany, poziom wejścia bez zmian.
- Osobna baza na test 2, żeby statystyki nie mieszały się z testem 1 (wyniki testu 1 są już w `results/live/test1/`): przed startem API przenieś starą bazę, np. `mv data/api/voice_access.db data/api/voice_access_test1.db` (nie commitować, `*.db` jest w `.gitignore`).
- `python -m src.api.main`, potem http://127.0.0.1:8000/; `GET /health` musi zwrócić `replay_enabled: true`.
- Ta sama przeglądarka (i jej wersja) do rejestracji i wszystkich prób; jej nazwę i wersję dopisz w `PLAN.md` przy wynikach testu 2.
- Rejestracja `spk01` w przeglądarce: mowa swobodna, ok. 20–30 cm od mikrofonu.
- Scenariusz ustawiaj w polu „Scenariusz” przed każdą próbą; po wyniku zapisz numer próby, CM score i decyzję CM z odpowiedzi.

Scenariusze (etykieta w UI → liczba prób):
1. `genuine` (≥ 20): właściciel czyta wyświetlone cyfry na żywo, ok. 20–30 cm od mikrofonu.
2. `wrong_digits` (5): właściciel na żywo czyta inny ciąg cyfr niż wyświetlony.
3. `impostor`: tylko jeśli inna osoba podpisała zgodę (`docs/consent_form.md`); czyta wyświetlone cyfry. Bez zgody pomiń.
4. `replay` A (5): stare nagranie cyfr właściciela (klip z korpusu) odtwarzane z telefonu z 20 cm. Spodziewane odrzucenie przez cyfry (inny ciąg niż wyzwanie), niezależnie od CM.
5. `replay` B (≥ 10), atak silny: po pojawieniu się wyzwania przeczytaj te cyfry do dyktafonu telefonu (strona nagrywa dopiero po kliknięciu, więc nie trzeba odchodzić od laptopa); potem kliknij nagrywanie na stronie i odtwórz nagranie z telefonu z 20 cm, wszystko w czasie TTL wyzwania (`api.challenge_ttl_seconds`). Cyfry są poprawne, więc odrzucić może tylko CM (lub spadek wyniku ECAPA). UI nie ma pola notatki: wszystkie próby B wykonaj w jednym bloku, bez innych prób pomiędzy, i zapisz zakres czasu oraz numery pierwszej i ostatniej próby (A i B mają tę samą etykietę `replay`; rozdzielenie po `id`/`created_at_iso` w `attempts.csv`).
   - Próba, która wygasła (`expired`), nie liczy się do 10; powtórz ją.
   - Nagrania z dyktafonu usuń z telefonu po teście.

Po teście:
```
python -m src.eval.live_stats --out results/live/test2/
```
Zakres prób B (id lub czas) oraz nazwę i wersję przeglądarki dopisz w `PLAN.md` przy wynikach testu 2.

## Seria multi1

Kryteria są w [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md), analiza w
[`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md). Oba dokumenty powstały przed nagraniami.
Czasy sesji są szacunkiem ze znaczników czasu próby generalnej, zrobionej przez jedną, wprawioną osobę.
Nowym osobom zajmie to dłużej, dlatego harmonogram ma zapas.

### Warunki startu
Nie nagrywaj nikogo, dopóki wszystkie punkty nie są spełnione. Programy odmawiają pracy bez zamrożenia.
1. Zakończony i scalony osobny etap zmian w kodzie: szyfrowanie wzorców głosu, kontrola jakości
   rejestracji, PIN, pomiar czasu i zasobów. Próg mówcy, detektor i jego próg pozostają bez zmian.
   Gotowy musi być też skrypt analizy, bo leży w `src/`, które podlega zamrożeniu.
2. `pytest -q`, `ruff check src tests` i testy frontendu przechodzą; `npm run build` wykonane.
3. Próba generalna na `spk01` na kopii configu, np. `data/rehearsal/rehearsal.yaml`: inne `paths.results_dir`
   i `paths.manifests_dir`, `root`, `freeze_dir` (wszystko w `data/`), `api.db_path`, `api.template_encryption.key_file` (**osobny klucz**, np.
   `~/.config/voice-access/rehearsal.key`), `resource_usage.session_log` oraz `start_approved: true`.
   Config próby rób z aktualnego `config.yaml`; po zmianie kodu lub ustawień potrzebna jest nowa kopia i nowy katalog.
   Żeby zmieścić obie sesje w jednym podejściu: `min_session_gap_hours: 0`, sesja 1 `main` 5 ciągów, sesja 2
   `main` 5 i `other_mic` 2, `replay_source_strings: 5` (tylko w próbie; serii to nie zmienia).
   Wszystkie programy, także API, przyjmują `--config data/rehearsal/rehearsal.yaml`. API odrzuca config z tą samą
   bazą lub tym samym kluczem co `config.yaml`. Po próbie skasuj jej bazę, klucz i dane.
4. W `config.yaml` ustalone przed zamrożeniem: grupy (`live.groups`), etykiety mikrofonu i pokoju,
   `start_approved: true`. Zmiany zapisane w commicie.
5. Zamrożenie: `python -m src.data.freeze --series multi1`, potem commit `results/series/multi1/`
   (commit systemu, kopia configu, sumy kontrolne modeli i strony, progi, wersje pakietów).
6. Kopie zapasowe i synchronizacja w chmurze wyłączone dla danych serii (patrz "Usuwanie danych").
7. Klucz szyfrowania wzorców utworzony, a jego kopia leży offline: nie w chmurze i nie razem z kopią bazy
   ([`docs/SECURITY.md`](docs/SECURITY.md)). Utrata klucza oznacza rejestrację wszystkich od nowa.

**Do końca serii system się nie zmienia**: kod w `src/` i `frontend/`, `config.yaml`, modele, pakiety,
przeglądarka i jej wersja, poziom wejścia mikrofonu, głośność urządzeń. Commity zmieniające tylko
dokumenty są dozwolone. Programy nagrywające sprawdzają zamrożenie przy każdym starcie. Jeżeli zmiana
jest nieunikniona, przerwij serię i opisz to; danych sprzed zmiany i po niej nie wolno łączyć.

### Uczestnicy
- Cel: 8 osób razem ze `spk01`; minimum 3. Tylko osoby pełnoletnie z podpisaną zgodą.
- `spk01`, `spk02`, `spk07` i `spk08` nagrywają sesje w różne dni, `spk03`-`spk06` tego samego dnia. Wyniku grupy
  "różne dni" nie wolno opublikować, jeśli ma mniej niż 3 nowe osoby (plan analizy, punkt 10).
- `spk01` nagrywa obie sesje od nowa. Stare nagrania 6-cyfrowe nie wchodzą do tej serii.
- Identyfikator `spkNN` jest też nazwą konta w systemie. Imion nie wpisuje się nigdzie poza
  prywatnym arkuszem kluczy.

### Materiał na osobę

| Część | Materiał | Szacunek (w harmonogramie) |
|---|---|---|
| Sesja 1 | swobodna mowa 60 s, 10 ciągów cyfr, rejestracja konta w przeglądarce (ok. 60 s mowy) | 15-20 min (25) |
| Sesja 2, warunek `main` | 30 ciągów cyfr | ok. 10 min z instrukcją (10) |
| Sesja 2, test na żywo | 49 prób | ok. 30 min (40) |
| Sesja 2, warunek dodatkowy | 10 ciągów: inny mikrofon **albo** inny pokój | 5-10 min (10) |
| Odtworzenia, bez uczestnika | 10 ciągów x 3 urządzenia x 2 odległości = 60, do tego 10 z warunku dodatkowego | ok. 35 min (40) |

- Ciągi to 4 różne cyfry z tego samego generatora co wyzwania w API (`challenge.*`).
- Rejestracja zawsze z sesji 1, test zawsze z sesji 2.
- Rozpoczętą sesję można dokończyć innego dnia, np. po północy: program ostrzega i podaje obie daty. Sesji 1 nie
  da się już uzupełnić po rozpoczęciu sesji 2. Przerwa i typ dnia liczą się od ostatniego klipu sesji 1 do pierwszego
  klipu sesji 2.
- Przerwa między końcem sesji 1 a początkiem sesji 2: co najmniej 3 godziny. Przed sesją 2 uczestnik
  wstaje, wychodzi z pokoju i zajmuje miejsce od nowa. Indeks zapisuje datę i godzinę każdego klipu
  (`recorded_at`); `python -m src.data.own --series multi1` liczy przerwę i typ dnia
  (`same_day` / `different_day`).
- **Mów ok. pół sekundy po „SPEAK”**, nie równo z nim. „SPEAK” pojawia się dopiero wtedy, gdy mikrofon już
  nagrywa, a dźwięk z odliczania nie trafia do klipu. Tak samo przy odtworzeniach: play dopiero po „PLAY NOW”.
- Ostrzeżenie `the START may be cut off` lub `the END may be cut off` mówi tylko, że na brzegu klipu jest
  głośno. Decyduje operator: **ucięty klip powtórz przez `r`, zanim go przyjmiesz**. O powtórzeniu nigdy nie decyduje
  wynik rozpoznania mówcy, cyfr ani detektora.
- `r` powtarza nagranie od razu, a odrzucony klip nie jest zapisywany. Klipu przyjętego nie nagrywa
  się ponownie i nie usuwa. Pomyłka uczestnika w cyfrach: `r` tylko przed przyjęciem klipu.

**Nieudana rejestracja konta.** Serwer sprawdza długość mowy, poziom, przesterowanie, szum i to, czy mówi
jedna osoba. Po odrzuceniu popraw to, co wskazuje komunikat, i nagraj ponownie: razem **najwyżej 3
nagrania**. Nagranie bez głosu z wyciszonego mikrofonu się nie liczy. Po trzecim odrzuceniu osoba nie ma konta: nie robi bloków na własne konto, robi `impostor`, a
pozostali w jej grupie dodają do komendy bloku `impostor` opcję `--not-enrolled spkNN`. Samo ostrzeżenie nie
jest powodem do powtórzenia. Pełna reguła: plan analizy, punkt 3.

### Przed każdą sesją
1. Zasilanie z sieci, tryb niskiego zużycia energii wyłączony.
2. Zamknięte wszystkie inne programy, także działające w tle (komunikatory, chmura, druk 3D). Zostają
   terminal i jedna przeglądarka z jedną kartą.
3. Uruchomione API, potem zapis pamięci i swapu (dopisuje wiersz do `data/manifests/multi1_resources.csv`):
```
python -m src.eval.resource_usage snapshot --label spk02_s2
```
   Program ostrzega, gdy komputer pracuje na baterii. Duży swap po zamknięciu programów: uruchom komputer
   ponownie **przed** sesją, nigdy w jej trakcie.

4. Przed pierwszą sesją dnia i po każdej zmianie mikrofonu: test mikrofonu. Niczego nie zapisuje. W każdej z 5 rund
   powiedz krótkie słowo zaraz po „SPEAK”; wszystkie mają być `whole`:
```
python -m src.data.mic_test
```
   Raz przed pierwszą sesją serii i po zmianie mikrofonu, głośnika albo wersji systemu: test wielokrotnego otwarcia
   i zamknięcia, bez mówienia; ma dojść do 100/100. Drugi wariant cicho odtwarza ton z komputera i jest potrzebny tylko
   wtedy, gdy to komputer odtwarza klipy. W serii odtwarza je telefon albo tablet:
```
python -m src.data.mic_test --cycles 100
python -m src.data.mic_test --cycles 100 --playback
```
   Gdy program ostrzeże, że urządzenie dźwięku nie zamknęło się w czasie: przyjmij klip jak zwykle, a potem uruchom
   program ponownie tą samą komendą. Zapisane klipy zostaną pominięte.

### Warunek dodatkowy
- Zmienia się **jeden czynnik**: `other_mic` (inny mikrofon, ten sam pokój) albo `other_room` (inny
  pokój, ten sam mikrofon). Program odrzuca kombinację dwóch zmian.
- **Wybrany warunek: `other_mic`** dla wszystkich, mikrofon USB, etykieta `ext_mic` (decyzja przed zamrożeniem). Rozdzielenie osób na dwa
  warunki dałoby za mało osób w każdym.
- Odtworzenia: 10 ciągów z telefonu z 20 cm, nagrane tym samym mikrofonem i w tym samym pokoju co ich
  źródła. Obowiązkowo dla `spk02`, `spk03` i `spk04`, u pozostałych także, jeśli nagrali ten warunek.
- **Stałe ustawienie mikrofonu USB, takie samo u wszystkich osób**, bo odtworzenia przez ten mikrofon są wyraźnie cichsze niż przez
  wbudowany:
  - telefon 20 cm od mikrofonu, mierzone od głośnika telefonu do przodu mikrofonu; głośnik telefonu skierowany w przód
    mikrofonu (stronę, do której się mówi) i niczym niezasłonięty;
  - mikrofon zawsze w tym samym miejscu i ustawieniu na biurku, telefon na podstawce, nie w ręce;
  - poziom wejścia mikrofonu USB (Ustawienia systemowe → Dźwięk → Wejście, a jeśli mikrofon ma pokrętło, także ono) i głośność
    telefonu ustaw raz przed pierwszą osobą, zapisz przy arkuszu kluczy i nie zmieniaj do końca serii;
  - po przełączeniu wejścia na USB sprawdź, czy poziom jest taki jak zapisany. Cichego odtworzenia nie poprawia się
    głośnością ani odległością u jednej osoby.

### Odtworzenia
- **W tym samym pokoju co sesja 2** (obowiązkowo) i najlepiej tego samego dnia (zalecenie). Innego dnia program
  wypisuje ostrzeżenie z obiema datami i nagrywa dalej; o terminie decyduje operator. Raport serii podaje liczbę
  takich odtworzeń. Ich tło może być inne niż w klipach źródłowych, więc odkładaj je tylko wtedy, gdy trzeba.
- **Głośnik `bt_speaker` jest połączony z telefonem, nie z komputerem.** Klip puszczasz z telefonu, a dźwięk idzie z
  głośnika; odległość mierzy się od głośnika do mikrofonu. Dlatego wszystkie trzy urządzenia mają w komendzie
  `--manual`. W pierwszym korpusie głośnik był sterowany z komputera.
- **Ta sama głośność u wszystkich osób**: ustaw ją raz dla telefonu, tabletu i głośnika (dla głośnika także na
  telefonie, który nim steruje), zapisz przy arkuszu kluczy i nie zmieniaj do końca serii.
- Przed pierwszym klipem każdej komendy przeczytaj linię `System input:`. Ma w niej być mikrofon wbudowany, a przy
  `other_mic` mikrofon USB. Program tylko wypisuje nazwę i nie sprawdza, czy pasuje do warunku. Gdy jest zła, przerwij
  przez Ctrl+C, zmień wejście w macOS i uruchom komendę ponownie.
- Odtwarzane jest pierwszych 10 ciągów warunku, więc nikt nie wybiera klipów.
- Urządzenia, odległości, głośność i kontrola pierwszego klipu: jak w "Replay recordings".
- **Przed Enter porównaj nazwę pliku na telefonie lub tablecie z nazwą w terminalu** (`Have … ready`). Muszą być takie same.
- Po każdym nagraniu, a przed pytaniem Enter/`r`/`s`, program porównuje odtworzenie z klipami źródłowymi tej samej
  sesji i warunku. Porównuje sam dźwięk (głośność w pasmach częstotliwości), nigdy wynik mówcy, cyfr ani detektora:

| Ostrzeżenie | Znaczenie | Co zrobić |
|---|---|---|
| `WRONG CLIP? This sounds like …` | lepiej pasuje inny klip; program podaje jego nazwę | sprawdź nazwę na telefonie, `r`, puść właściwy klip |
| `does not clearly match …` | nie pasuje wyraźnie żaden klip, np. nic nie odtworzono albo był hałas | sprawdź głośność i nazwę klipu, potem `r` |
| `the START / END of the speech … is missing` | brakuje początku albo końca mowy, także po ciszy na początku nagrania | `r` |
| `could not be compared …` | samo porównanie się nie udało, nagranie jest całe | po przyjęciu przerwij przez Ctrl+C, zanim ruszy następny klip, i odsłuchaj |

- **Pomruk albo trzask na początku a ucięta mowa.** Ostrzeżenie `sound from 0.00 s on: the START may be cut off` mówi tylko, że na początku
  klipu jest głośno. Przy mikrofonie USB może je wywołać niski, gasnący pomruk zaraz po naciśnięciu Enter. Jak rozróżnić:

| Co widać | Znaczenie | Co zrobić |
|---|---|---|
| tylko `sound from … s on`, bez `the START of the speech … is missing`, a klip puszczony po `PLAY NOW` | pomruk albo trzask przed mową; początek mowy jest w nagraniu | Enter |
| także `the START of the speech … is missing` | ucięta mowa | `r` |
| klip puszczony przed `PLAY NOW` albo nie masz pewności | mowa może być ucięta | `r` |
| nagranie osoby, nie odtworzenie (tu nie ma porównania ze źródłem) | liczy się to, czy osoba zaczęła mówić po `SPEAK` | zaczęła po `SPEAK`: Enter; wcześniej albo nie masz pewności: `r` |

  Żeby pomruk był słabszy, naciskaj Enter lekko, nie dotykaj biurka i odczekaj ok. sekundy po `PLAY NOW`, zanim puścisz klip.
  Przyjęty klip można odsłuchać: pomruk cichnie przed pierwszą cyfrą, a pierwsza cyfra jest cała.
- Ostrzeżenie niczego nie odrzuca i nie powtarza; decyduje operator. Bardzo krótkich ucięć nie wykrywa, a urwany
  koniec wykrywa słabiej niż początek, bo maskuje go pogłos. Brak ostrzeżenia nie zastępuje więc odsłuchu pierwszego klipu.
- **Odtworzenie powtarza się tylko z powodu złego klipu, ucięcia albo zakłócenia**, przez `r`, zanim zostanie
  przyjęte. Nigdy z powodu wyniku mówcy, cyfr ani detektora.
- **Głośnik Bluetooth usypia w ciszy** i budzi się dopiero na mowie, przez co ginie jej początek. Przed **każdym** klipem z
  głośnika, u wszystkich osób tak samo: puść z telefonu ten sam krótki dźwięk, poczekaj, aż się skończy, od razu
  naciśnij Enter i po `PLAY NOW` puść klip. Dźwięk budzący nie może trafić do nagrania. Jeśli głośnik ma
  automatyczne wyłączanie, wyłącz je na czas serii. Gdy mimo to pojawi się ostrzeżenie o początku, powtórz to samo przez `r`.

### Test na żywo
Osobna baza dla serii. Konta powstają w sesji 1, próby odbywają się w sesji 2 mikrofonem `laptop_mic`,
w trybie testowym panelu. Kolejność bloków jest stała:

| Blok (`--block`) | Prób | Etykieta w panelu | Przebieg |
|---|---|---|---|
| `genuine` | 20 | genuine | uczestnik czyta wyświetlone cyfry na swoje konto |
| `wrong_digits` | 5 | wrong_digits | uczestnik czyta cyfry wyświetlone, ale w odwrotnej kolejności |
| `impostor` | 9 | impostor | uczestnik czyta wyświetlone cyfry na konta 3 innych osób, po 3 próby |
| `replay_old` | 5 | replay | klipy cyfr z sesji 1 uczestnika z telefonu, 20 cm, na jego konto |
| `replay_challenge` | 10 | replay | uczestnik czyta bieżące cyfry do dyktafonu telefonu, operator odtwarza to z 20 cm przed upływem 60 s |

**Podszywanie się.** Konta atakowane wynikają z grupy: każda osoba atakuje 3 następne z listy, cyklicznie.
W grupie każde konto dostaje więc dokładnie 9 prób, po 3 od 3 różnych osób. Blok nie wystartuje, dopóki
wszystkie 3 konta nie mają wzorca. Pierwsza grupa niczym się nie różni od następnych, bo najpierw **cała
grupa** przechodzi sesję 1 z rejestracją konta, a dopiero potem zaczyna się pierwsza sesja 2.

| Grupa | Osoba | Atakowane konta |
|---|---|---|
| 1 | `spk01` | `spk02`, `spk03`, `spk04` |
| 1 | `spk02` | `spk03`, `spk04`, `spk01` |
| 1 | `spk03` | `spk04`, `spk01`, `spk02` |
| 1 | `spk04` | `spk01`, `spk02`, `spk03` |
| 2 | `spk05`-`spk08` | tak samo, w obrębie grupy 2 |

Inna liczba osób (popraw `live.groups` przed zamrożeniem): 4-7 osób to jedna grupa, a sesję 1 wszyscy
kończą przed pierwszą sesją 2. Przy 3 osobach są tylko 2 inne konta, więc bloku `impostor` na żywo się
nie robi, a WN-02 pozostaje bez oceny. Gdy ktoś zrezygnuje w trakcie, planu ataków się nie zmienia;
podaje się faktyczne liczby prób.

**Dziennik prób.** `src.eval.live_log` działa w drugim oknie terminala. Uruchom go **przed pierwszą próbą bloku**.
Każdą nową próbę sam pokazuje: numer, godzinę, scenariusz i konto, nigdy wynik. Wtedy, przed następną próbą:
Enter (ważna) albo powód z listy. Dziennik zapisuje, kto mówił, blok, urządzenie, ważność i godzinę.
Wpis zrobiony po kolejnej próbie dostaje znacznik `late` i takie wykluczenie nie jest uznawane. Gdy pojawi się
`ATTEMPTS NOT LOGGED`, przerwij próby i uzupełnij wpisy.

**Próba nieważna** tylko z powodu z zamkniętej listy, bez względu na wynik na ekranie:

| Powód | Kiedy |
|---|---|
| `expired` | minął czas wyzwania |
| `no_audio` | nikt nie mówił, nic nie odtworzono albo nagranie zatrzymano przed końcem cyfr |
| `wrong_setup` | złe konto, etykieta, urządzenie lub odległość |
| `interruption` | hałas z zewnątrz, inna osoba mówi, dzwoni telefon |
| `technical` | błąd serwera, przeglądarki lub mikrofonu |

- Odrzucenie prawowitego uczestnika, przejęzyczenie, ciche mówienie i niski wynik **nie** są powodem.
- Przy zupełnej ciszy (np. wyciszony mikrofon) panel pokazuje „W nagraniu nie słychać głosu”. Serwer nie zapisuje
  takiej próby i nie liczy jej do limitu, ale zużywa cyfry. Wpisz `no_audio`, gdy dziennik czeka na próbę (wpis bez
  numeru), sprawdź mikrofon i pobierz nowe cyfry. Gdy mikrofon nagrał sam szum, próba jest zapisana z numerem;
  też wpisz `no_audio`.
- `expired` przy próbie z numerem ustala baza; ręczny wpis przy ocenionej próbie program odrzuca. Gdy cyfry wygasły,
  a nic nie wysłano, próby nie ma w bazie: wpisz `expired`, gdy dziennik czeka na próbę (wpis bez numeru).
- Próbę nieważną powtarza się od razu w tym samym bloku, aż do planowanej liczby prób ważnych.
- Wyniki podaje się z wykluczeniami i bez nich.

**Pierwsza próba po starcie serwera** jest wolniejsza, dlatego dziennik oznacza ją osobno: przy pierwszym
bloku po każdym uruchomieniu API dodaj `--first-after-start`. Serwera nie restartuj w trakcie sesji.

### Harmonogram
Na jeden dzień realnie: **2 osoby w całości** (obie sesje i odtworzenia) i sesja 1 dwóch kolejnych, z
zakończeniem ok. 16:30. Trzecia cała osoba przesuwa koniec na ok. 18:20 i jest górną granicą dla jednego
operatora.

Dzień 1 (grupa 1):

| Godzina | Zadanie |
|---|---|
| 9:00-9:25 | sesja 1 `spk03` |
| 9:30-9:55 | sesja 1 `spk04` |
| 10:00-10:25 | sesja 1 `spk01` |
| 10:30-10:55 | sesja 1 `spk02`; od teraz istnieją 4 konta |
| 10:55-13:00 | przerwa, kontrola indeksu |
| 13:00-14:00 | sesja 2 `spk03` |
| 14:00-14:40 | odtworzenia `spk03` |
| 14:50-15:50 | sesja 2 `spk04` |
| 15:50-16:30 | odtworzenia `spk04`, kontrola indeksu, usunięcie plików z telefonu i tabletu |

Dzień 2: 10:00-11:40 sesja 2 i odtworzenia `spk01`, 11:50-13:30 to samo dla `spk02`.

Dzień 3 (grupa 2): układ jak w dniu 1.

| Godzina | Zadanie |
|---|---|
| 9:00-9:25 | sesja 1 `spk05` |
| 9:30-9:55 | sesja 1 `spk06` |
| 10:00-10:25 | sesja 1 `spk07` |
| 10:30-10:55 | sesja 1 `spk08`; od teraz istnieje 8 kont |
| 10:55-13:00 | przerwa, kontrola indeksu |
| 13:00-14:40 | sesja 2 i odtworzenia `spk05` |
| 14:50-16:30 | sesja 2 i odtworzenia `spk06`, kontrola indeksu, usunięcie plików z telefonu i tabletu |

Dzień 4: 10:00-11:40 sesja 2 i odtworzenia `spk07`, 11:50-13:30 to samo dla `spk08`.

Tego samego dnia nagrywają `spk03`-`spk06`, w różne dni `spk01`, `spk02`, `spk07` i `spk08`.

### Komendy dla jednego uczestnika
Przykład dla `spk02`. Wszystko w katalogu projektu, z aktywnym `.venv`. Każdy program po przerwaniu
wznowi pracę od brakujących klipów. API (`src.api.main`) działa w osobnym oknie terminala.

Raz na początku serii: odłóż starą bazę i załóż konto administratora w nowej. `init-key` tylko wtedy, gdy
klucza jeszcze nie ma (istniejącego program nie nadpisze).
```
mv data/api/voice_access.db data/api/voice_access_before_multi1.db
python -m src.api.admin init-key
python -m src.api.admin create-admin --name <login>
```

Przed każdym nagrywaniem sprawdź linię `System input:`, którą wypisuje program: to nazwa wejścia, z którego nagra.

Sesja 1 (wejście audio macOS: mikrofon wbudowany):
```
python -m src.data.freeze --series multi1 --check
python -m src.data.record --series multi1 --speaker spk02 --session 1 --consent
python -m src.api.main
```
W panelu załóż konto o nazwie `spk02` i nagraj ok. 60 s swobodnej mowy.

Sesja 2, co najmniej 3 godziny później. Nagrania, potem test na żywo (`--first-after-start` tylko wtedy,
gdy API właśnie uruchomiono):
```
python -m src.data.record --series multi1 --speaker spk02 --session 2 --consent
python -m src.api.main
python -m src.eval.live_log --series multi1 --speaker spk02 --block genuine --first-after-start
python -m src.eval.live_log --series multi1 --speaker spk02 --block wrong_digits
python -m src.eval.live_log --series multi1 --speaker spk02 --block impostor
python -m src.eval.live_log --series multi1 --speaker spk02 --block replay_old --playback phone --distance 20
python -m src.eval.live_log --series multi1 --speaker spk02 --block replay_challenge --playback phone --distance 20
```
Warunek dodatkowy: przełącz wejście audio macOS na drugi mikrofon i sprawdź nazwę, którą wypisze program.
```
python -m src.data.record --series multi1 --speaker spk02 --session 2 --condition other_mic --device ext_mic --consent
```
Dla `other_room` zamiast tego: `--condition other_room --room room_b`.

Odtworzenia bez uczestnika. Najpierw warunek dodatkowy (drugi mikrofon jest jeszcze włączony), potem powrót
na mikrofon wbudowany:
```
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --condition other_mic --device phone --distance 20 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device phone --distance 20 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device phone --distance 100 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device tablet --distance 20 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device tablet --distance 100 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device bt_speaker --distance 20 --manual
python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 --device bt_speaker --distance 100 --manual
python -m src.data.own --series multi1
```

### Analiza po serii
Jedna komenda liczy wszystko z planu analizy (ok. 1,5 s na klip z cyframi, przy 8 osobach ok. 10 minut). Druga
robi tabelę wymagań WF i WN:
```
python -m src.eval.series_analysis --series multi1 --run-id multi1_main
python -m src.eval.requirements_table --series multi1 --run-id multi1_requirements --analysis results/series_analysis/multi1_main
```
Do repo trafiają tylko pliki zbiorcze (`report.md`, `tables.docx`, wykresy, `metrics.json`). Wyniki pojedynczych
klipów i prób są w `local/`, poza repo. Opcjonalny nowy trening detektora, tylko po zapisaniu wyniku głównego:
```
python -m src.eval.retrain_cm --series multi1 --run-id multi1_retrained --analysis results/series_analysis/multi1_main
```

### Usuwanie danych
Przed serią: wyłącz synchronizację dyktafonu telefonu z chmurą i wyklucz `data/raw/own_multi1` oraz
`data/api` z kopii Time Machine (`tmutil addexclusion <ścieżka>`). Klipy przenoś tylko lokalnie.

Tego samego dnia po odtworzeniach usuń z telefonu i tabletu klipy oraz nagrania z dyktafonu, także z folderu
"Ostatnio usunięte".

Po wycofaniu zgody (dane jednej osoby, najpóźniej w 7 dni) punkty 1-5 wykonuje program. Zatrzymaj API i
najpierw obejrzyj podgląd (niczego nie zmienia):
```
python -m src.data.delete_person --series multi1 --speaker spk02
python -m src.data.delete_person --series multi1 --speaker spk02 --delete
```
Druga komenda usuwa dopiero po wpisaniu identyfikatora. Raport w `data/deletion_reports/` nie zawiera
identyfikatora i wymienia, co zostało do zrobienia ręcznie. **Samo usunięcie konta w panelu nie wystarcza**:
zostają próby na cudze konta, nagrania, kopie bazy i nazwa w dzienniku administratora.

Zakres, także przy usuwaniu danych wszystkich w terminie ze zgody:
1. nagrania i odtworzenia: `data/raw/own_multi1/<spkNN>/` oraz ich wiersze w `recordings.csv`,
   `live_log.csv`, `data/manifests/multi1_own_manifest.csv` i `data/manifests/multi1_resources.csv`;
2. konto: razem z nim znikają wzorce głosu, wyzwania, próby na to konto i dziennik rejestracji; wpisy
   w `audit_log` zostają, ale bez nazwy, numeru konta i szczegółów;
3. próby tej osoby na **cudze** konta: panel ich nie usuwa, numery są w `live_log.csv` (`speaker`);
4. kopie bazy i indeksu (`data/api/*.db`, pliki `*.bak*`), a po usunięciu wierszy `VACUUM` bazy;
5. lokalne wyniki pojedynczych prób i modele uczone na nowych nagraniach (`results/*/multi1_*/`);
6. nagrania odrzucone, jeśli gdziekolwiek zostały zapisane, oraz pliki na telefonie i tablecie;
7. kopie zapasowe, jeśli mimo wykluczenia powstały, oraz wiersz w arkuszu kluczy.

Sprawdź skutek wyszukaniem `spkNN` w `data/` i `results/`. Datę usunięcia zapisz w arkuszu kluczy.
Zbiorczych metryk już opublikowanych nie da się wycofać z historii repo; mówi o tym zgoda.
