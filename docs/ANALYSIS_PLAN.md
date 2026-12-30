# Plan analizy serii `multi1`

Zapisany **przed nagraniami** i po pierwszej serii badań (korpus `spk01`, testy na żywo 1 i 2), której
wyniki były znane. Po nagraniu pierwszej osoby nie zmienia się progów, kryteriów, definicji ani reguł
wykluczeń. Odstępstwa opisuje się osobno, z datą i powodem. Kryteria: [`REQUIREMENTS.md`](REQUIREMENTS.md),
przebieg nagrań: [`RECORDING_PROTOCOL.md`](../RECORDING_PROTOCOL.md).

## 1. Badany system
Zamrożony, bez douczania i bez zmiany progów:

| Element | Wartość |
|---|---|
| Próg mówcy (ECAPA, cosinus) | 0,46715521812438965 z `results/challenge/cv_full_seed1234/metrics.json` |
| Detektor odtworzeń | `results/replay/own_spk01_ctrl_hp_noc0_seed1234`, `gmm`, podział `unseen_device` |
| Próg detektora | 1,9910572112891252 |
| SHA-256 modelu detektora | `f8211fbc68958cd94c67da4d03171dc935f27d96c9859bd5e6238a3a133b2dad` |
| Cyfry | 4 różne cyfry, Whisper `small`, zgodność całego ciągu |

`src.data.freeze` odmawia zamrożenia, jeśli progi lub model są inne. Pozostałe sumy kontrolne, commit
i config są w `results/series/multi1/`.

## 2. Dane
- **Wynik główny: tylko nowi mówcy** (`spk02` i dalsi). `spk01` podaje się osobno, bo detektor uczył
  się na jego głosie, mikrofonie i pokoju.
- Rejestracja: swobodna mowa z sesji 1. Test: ciągi cyfr z sesji 2. Ciągi z sesji 1 nie wchodzą do testu.
- Wynik główny obejmuje warunek `main`. Warunki `other_mic` i `other_room` liczy się oddzielnie.
- Pierwszy korpus (6 cyfr, `data/raw/own/`) nie jest łączony z tą serią.

## 3. Miary

| Miara | Definicja | Próby na nową osobę |
|---|---|---|
| FAR offline | ciąg z sesji 2 zgłoszony na konto innej osoby, wyzwanie równe wypowiedzianym cyfrom; błąd = przyjęcie przez mówcę i cyfry **bez detektora** | 30 x liczba pozostałych kont |
| FAR na żywo | blok `impostor`; błąd = dostęp przyznany przez cały system | 9 |
| FRR offline | ciąg z sesji 2 na własne konto; błąd = odrzucenie przez cały system z detektorem | 30 |
| FRR na żywo | blok `genuine`; błąd = odmowa dostępu | 20 |
| APCER offline | odtworzenie przyjęte przez detektor jako żywa mowa | 20 na urządzenie |
| BPCER offline | żywy ciąg z sesji 2 odrzucony przez detektor | 30 |
| APCER, bieżące wyzwanie | blok `replay_challenge`; błąd = detektor przyjął | 10 |
| Ataki wpuszczone przez system | blok `replay_challenge`; błąd = dostęp przyznany | 10 |
| Czas odpowiedzi | `latency_s`: praca serwera od dekodowania do decyzji, bez nagrywania i sieci | 49 |
| Nieudane rejestracje (FTE) | osoby bez wzorca po 3 nagraniach / osoby, które próbowały się zarejestrować | 1 osoba |

FAR offline liczy się bez detektora, żeby odrzucenia przez detektor nie poprawiały wyniku weryfikacji
mówcy; wariant z detektorem podaje się obok. **FAR offline i FAR na żywo to dwa osobne wyniki** z osobną
liczbą prób, granicą i kryterium. Nie wolno ich sumować. Test na żywo sprawdza, czy działający system
zachowuje się jak w badaniu offline, i nie służy do wykazania FAR <= 5%.

**Odtworzenia** podaje się osobno dla każdego typu ataku (klipy korpusu, `replay_old`,
`replay_challenge`) oraz dla każdego urządzenia i odległości, a do tego **najgorszy wynik**. O ocenie
decyduje najgorsze urządzenie. Średniej z urządzeń nie podaje się bez rozbicia. Detektor widział
w treningu `bt_speaker` i `phone`; tylko `tablet` jest dla niego nowym urządzeniem.

Dla `wrong_digits` podaje się liczbę przyjętych prób, bez kryterium statystycznego.

**Rejestracja.** Serwer odrzuca nagranie, które nie przejdzie kontroli jakości (`api.enroll_quality`), i
zapisuje wynik bez dźwięku i bez wzorca (tabela `enroll_attempts`; zliczenia w `enrollment` pliku
`stats.json` z `src.eval.live_stats`). Reguła, wspólna dla wszystkich:
- Osoba ma **najwyżej 3 nagrania** (pierwsze i 2 powtórzenia) w sesji 1. Przed powtórzeniem poprawia się to,
  co wskazał komunikat. Przerwane nagranie, którego nie wysłano, się nie liczy. Nie liczy się też
  nagranie bez głosu z wyciszonego mikrofonu (powód `no_speech`): to błąd sprzętu, a nie osoby; podaje się je
  osobno. Samo ostrzeżenie nie jest powodem do powtórzenia.
- Po 3 odrzuceniach rejestracja jest **nieudana**: osoba nie ma konta, nie bierze udziału w testach na żywo na
  własne konto i nie jest atakowana. Progów się dla niej nie łagodzi i nikim się jej nie zastępuje.
- Wchodzi do odsetka nieudanych rejestracji, a nie do FRR. Zostaje w wyniku offline, jeśli ma nagrania;
  wtedy wynik offline podaje się też bez niej.
- Atakować konta innych może normalnie (blok `impostor`).
- Podaje się: osoby bez wzorca / wszystkie osoby z dokładnym przedziałem 95%, liczbę odrzuconych nagrań
  i powody. Bez kryterium: przy 7-8 osobach przedział będzie bardzo szeroki.
- Próg zgodności głosu ustalono na LibriSpeech (czytany angielski, inne mikrofony), a progi poziomu,
  przesterowania i szumu na **2 nagraniach jednej osoby**. Odsetek odrzuceń w tej serii jest pierwszym
  sprawdzeniem tych progów na innych osobach; nie zmienia się ich w trakcie.

## 4. Kolejność
1. Zamrożony system na nowych mówcach: wszystkie miary i oceny kryteriów. To jest wynik główny.
2. `spk01` osobno, te same miary, bez ocen.
3. FAR i FRR dla progów od 0,20 do 0,80 co 0,01 oraz dla progu zamrożonego. To opis zależności: progu
   się na tej podstawie nie wybiera. EER tylko opisowo.
4. Osobno sesje z tego samego dnia i z różnych dni (`day_type`), bez ocen: w grupie z różnych dni są tylko
   1-2 nowe osoby, więc nie będzie podstaw do twierdzenia o różnicy.
5. Warunek dodatkowy: FRR, BPCER i APCER (telefon, 20 cm) obok `main` dla **tych samych osób**. Opisowo,
   bez ocen.
6. Ewentualny nowy trening, osobno (punkt 7).

## 5. Granice przedziałów
Próby jednej osoby i odtworzenia jednego nagrania źródłowego są zależne, więc nie liczy się ich jak
niezależnych.
- **Granica podstawowa** (`src/eval/criteria.py`): jednostronna 95%, dokładna (Clopper-Pearson) na
  efektywnej liczbie prób `n / (1 + (m - 1) * r)`, gdzie `m` to próby jednej osoby, a `r` średnia korelacja
  błędów między parami prób tej osoby, także par z tego samego nagrania źródłowego. Działa też przy
  zerze błędów.
- `r = 0,1` to **założenie, nie pomiar**. Zawsze podaje się też granice dla 0,05 i 0,2.
- Po nagraniach `r` szacuje się z danych (ANOVA, `estimate_icc`), a do oceny bierze się
  `max(0,1; oszacowanie)`. Przy zerze błędów oszacować się nie da i zostaje 0,1.
- Przy FAR korelację liczy się dwa razy, po osobie mówiącej i po atakowanym koncie; liczy się gorsza.
- **Bootstrap dwupoziomowy**, gdy są błędy: losowanie mówców, potem nagrań źródłowych (`eval.bootstrap`);
  przy FAR także kont. Przy zerze błędów daje [0, 0] i się go nie podaje.
- O ocenie decyduje **większa** z dwóch granic.
- Do porównania podaje się zwykły przedział dokładny z dopiskiem, że zakłada niezależność, oraz liczbę
  osób z co najmniej jednym błędem.

## 6. Ocena kryterium

| Wynik | Warunek |
|---|---|
| spełnione | górna granica mieści się w progu |
| nie wykazano | w progu mieści się tylko wynik punktowy |
| niespełnione | wynik punktowy przekracza próg |

"Nie wykazano" nie oznacza spełnienia i tak trzeba to opisać. Progów nie zmienia się po nagraniach.
Jeśli zabraknie danych (np. mniej niż 4 osoby i brak bloku `impostor`), pisze się "nie oceniano".

## 7. Nowy trening detektora (opcjonalny)
- Dopiero po zapisaniu wyników z punktu 4.1; nie zmienia on oceny kryteriów.
- Podział rozłączny po mówcach, połowa osób w części rozwojowej (ziarno 1234), `tablet` tylko w teście.
- Kandydaci ustaleni teraz: cechy podstawowe, z filtrem górnoprzepustowym, z filtrem i bez c0; każde
  z `gmm` i `svm`. Wariant i próg wybiera się **tylko na części rozwojowej**, z pominięciem kolejno
  jednego mówcy. Część testową ocenia się raz, dla jednego wybranego wariantu.
- Ta sama część testowa posłużyła wcześniej do oceny obecnego detektora, co trzeba podać przy wynikach.

## 8. Wykluczenia i braki
- Na żywo wyklucza się tylko próby z `valid = 0` i `late = 0`. Próba oznaczona jako nieważna z
  opóźnieniem (`late = 1`) zostaje w analizie. Wyniki podaje się z wykluczeniami i bez nich, z liczbą
  wykluczeń dla każdego powodu.
- Nagrania bez głosu (zupełna cisza) serwer nie ocenia i nie zapisuje jako próby. W dzienniku ma ono wpis
  `no_audio` bez numeru próby: wchodzi do liczby wykluczeń, a nie do wyników „bez wykluczeń”, bo nie ma decyzji.
- Offline nie usuwa się żadnego klipu z powodu wyniku. Brakujące klipy wylicza się.
- Osoba, która wycofała zgodę, znika z danych i z liczby osób.

## 9. Czas odpowiedzi
Mediana, p95 i maksimum, bez prób oznaczonych `first_after_start`; te podaje się osobno, każdą z osobna.
Obok podaje się, tylko opisowo, czasy etapów (`receive_s`, `decode_s`, `wait_s`, `cm_s`, `asr_s`,
`speaker_s`) i czasy z przeglądarki: nagranie, żądanie, od końca nagrania do wyniku i **od kliknięcia
„Nagraj” do wyniku na ekranie**. Czas z przeglądarki nie wchodzi do decyzji ani do WN-09. Przeglądarka
wysyła go raz na próbę; dla prób bez niego podaje się liczbę braków. Próby dłuższe niż 5 s wylicza się
razem z długością tekstu ASR i czasem etapów. Dla `replay_*` czas od kliknięcia obejmuje pracę
operatora, więc podaje się go osobno od `genuine`.
WN-09 ocenia się przez udział prób dłuższych niż 5 s, bo "p95 <= 5 s" i "najwyżej 5% prób trwa dłużej
niż 5 s" to to samo twierdzenie.

## 10. Publikacja
Do repo trafiają tylko metryki zbiorcze. Wyniki pojedynczych prób, wyniki pojedynczych osób (także pod
pseudonimem), modele i dziennik prób zostają lokalnie. Katalogi wyników tej serii mają przedrostek
`multi1_`, a `.gitignore` przepuszcza z nich tylko `metrics.json`, `config.yaml` i `run_info.json`.
Skrypt analizy nie może wpisywać do `metrics.json` wyników pojedynczych osób ani identyfikatorów prób.

## 11. Ograniczenia
Najwyżej 7 nowych osób, dobranych z dostępnych, jeden terminal i jeden operator, który zna scenariusz.
Podszywanie się bez naśladowania głosu. Brak syntezy mowy. Wyniki nie opisują całej populacji.
