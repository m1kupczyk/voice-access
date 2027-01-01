# Plan analizy serii `multi1`

Zapisany **przed nagraniami** i po pierwszej serii badań (korpus `spk01`, testy na żywo 1 i 2), której
wyniki były znane. Po nagraniu pierwszej osoby nie zmienia się progów, kryteriów, definicji ani reguł
wykluczeń. Odstępstwa opisuje się osobno, z datą i powodem. Niejasności i sprzeczności usunięto
**2026-12-30, przed pierwszym nagraniem**; lista zmian z powodami jest w punkcie 12. Kryteria: [`REQUIREMENTS.md`](REQUIREMENTS.md),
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
- Próba należy do osoby, która **mówi** (przy odtworzeniach: której głos odtworzono). Konto `spk01` jest
  więc w wyniku głównym celem ataków nowych osób, a próby `spk01` na cudze konta są w wyniku `spk01`.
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
  wtedy wynik offline podaje się też bez niej (jako mówcy i jako konta). O ocenie decyduje wynik z nią.
- Atakować konta innych może normalnie (blok `impostor`).
- Nagranie, którego serwer nie zdołał odczytać (`undecodable`), liczy się do 3. Osoba, której wzorzec powstał
  dopiero po trzecim liczonym nagraniu, jest nieudaną rejestracją, a konto odstępstwem od protokołu. Osoba z
  mniej niż 3 nagraniami i bez wzorca to rejestracja niedokończona; podaje się ją osobno.
- Podaje się: osoby bez wzorca / wszystkie **nowe** osoby, które próbowały, z dokładnym przedziałem 95%, liczbę
  odrzuconych nagrań i powody; `spk01` osobno. Bez kryterium: przy 7 osobach przedział będzie bardzo szeroki.
- Próg zgodności głosu ustalono na LibriSpeech (czytany angielski, inne mikrofony), a progi poziomu,
  przesterowania i szumu na **2 nagraniach jednej osoby**. Odsetek odrzuceń w tej serii jest pierwszym
  sprawdzeniem tych progów na innych osobach; nie zmienia się ich w trakcie.

## 4. Kolejność
1. Zamrożony system na nowych mówcach: wszystkie miary i oceny kryteriów. To jest wynik główny.
2. `spk01` osobno, te same miary, bez ocen i bez granic z punktu 5 (jedna osoba). **Publikowane:** `spk01` to
   autor pracy, który zgodził się na podanie swoich wyników zbiorczych (punkt 10).
3. FAR i FRR dla progów od 0,20 do 0,80 co 0,01 oraz dla progu zamrożonego, według definicji z punktu 3
   (offline, nowi mówcy), żeby wiersz progu zamrożonego był równy wynikowi głównemu. Obok FAR i FRR samego
   wyniku mówcy, bez cyfr i detektora. To opis zależności: progu się na tej podstawie nie wybiera. EER tylko
   opisowo, z samego wyniku mówcy.
4. Osobno sesje z tego samego dnia i z różnych dni (`day_type`), bez ocen: w planie są to 4 i 3 nowe osoby,
   więc nie będzie podstaw do twierdzenia o różnicy.
5. Warunek dodatkowy: FRR, BPCER i APCER (telefon, 20 cm) obok `main` dla **tych samych osób**. Opisowo,
   bez ocen.
6. Ewentualny nowy trening, osobno (punkt 7).

## 5. Granice przedziałów
Próby jednej osoby i odtworzenia jednego nagrania źródłowego są zależne, więc nie liczy się ich jak
niezależnych.
- **Granica podstawowa** (`src/eval/criteria.py`): jednostronna 95%, dokładna (Clopper-Pearson) na
  efektywnej liczbie prób `n / (1 + (m - 1) * r)`, gdzie `m` to próby jednej osoby (przy nierównych liczbach
  `Σm² / n`; przy równych to ta sama wartość), a `r` średnia korelacja
  błędów między parami prób tej osoby, także par z tego samego nagrania źródłowego. Działa też przy
  zerze błędów.
- `r = 0,1` to **założenie, nie pomiar**. Zawsze podaje się też granice dla 0,05 i 0,2.
- Po nagraniach `r` szacuje się z danych (ANOVA, `estimate_icc`), a do oceny bierze się
  `max(0,1; oszacowanie)`. Przy zerze błędów oszacować się nie da i zostaje 0,1.
- Przy FAR korelację liczy się dwa razy, po osobie mówiącej i po atakowanym koncie; liczy się gorsza.
- **Bootstrap dwupoziomowy**, gdy są błędy: losowanie mówców, potem nagrań źródłowych (`eval.bootstrap`);
  przy FAR także kont. Na żywo drugim poziomem jest pojedyncza próba. Granica jest jednostronna 95%, jak
  podstawowa. Przy zerze błędów daje [0, 0] i się go nie podaje.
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
Jeśli zabraknie danych, pisze się "nie oceniano". Tak jest, gdy nie ma prób albo są próby mniej niż 2 nowych
osób, a dla WN-02 także przy mniej niż 4 osobach w serii (razem ze `spk01`).

O ocenie decyduje wynik **z wykluczeniami** z punktu 8. WN-05 ocenia się osobno dla każdego urządzenia, z obiema
odległościami razem, i bierze najgorszą ocenę. Gdy któregoś urządzenia nie da się ocenić, WN-05 to "nie
oceniano", chyba że inne urządzenie przekracza próg ("niespełnione").

## 7. Nowy trening detektora (opcjonalny)
- Dopiero po zapisaniu wyników z punktu 4.1; nie zmienia on oceny kryteriów.
- Podział rozłączny po mówcach, połowa osób w części rozwojowej (ziarno 1234), razem ze `spk01`. Przy pełnym
  składzie (8 osób): część rozwojowa `spk03`-`spk06`, testowa `spk01`, `spk02`, `spk07`, `spk08`. `spk01` jest w
  części **testowej** przy 7-8 osobach, a w **rozwojowej** przy 3-6. Program zapisuje, gdzie trafił.
- `tablet` tylko w teście: nie wchodzi do treningu, wyboru wariantu ani progu. Test obejmuje wszystkie trzy
  urządzenia osób testowych, a wyniki podaje się **osobno dla urządzeń**.
- Żywa mowa i odtworzenia tylko z sesji 2, warunek `main`. Odtworzeń sesji 1 nie ma, więc z żywą mową z sesji 1
  detektor mógłby uczyć się dnia zamiast odtworzenia.
- Kandydaci ustaleni teraz: cechy podstawowe, z filtrem górnoprzepustowym, z filtrem i bez c0; każde
  z `gmm` i `svm`. Wariant i próg wybiera się **tylko na części rozwojowej**, z pominięciem kolejno
  jednego mówcy: najniższy EER, próg w punkcie EER. Część testową ocenia się raz, dla jednego wybranego wariantu.
- Remis EER rozstrzyga kolejność, zaczynając od obecnego wariantu: filtr bez c0 `gmm`, filtr bez c0 `svm`, filtr
  `gmm`, filtr `svm`, podstawowe `gmm`, podstawowe `svm`.
- Przy 8 osobach część rozwojowa to same osoby z sesjami jednego dnia, a testowa same z różnych dni. Różnicy
  wyników obu części nie da się więc przypisać samym mówcom.
- Ta sama część testowa posłużyła wcześniej do oceny obecnego detektora, co trzeba podać przy wynikach.
- Wyniki `spk01` podaje się osobno od pozostałych osób testowych. Wyniki są publiczne, gdy obie części mają co
  najmniej 3 nowe osoby.

## 8. Wykluczenia i braki
- Na żywo wyklucza się próby z `valid = 0` i `late = 0`. Próba oznaczona jako nieważna z opóźnieniem
  (`late = 1`) zostaje w analizie, z jednym wyjątkiem.
- **Wyjątek: obiektywne dane z bazy**, bez względu na `late` i na wpis operatora. Są dwa takie przypadki: próba
  odrzucona przed oceną (wygasłe albo już zużyte wyzwanie, więc nie ma żadnego wyniku) i próba na inne konto
  niż przewiduje blok. **Wynik próby (decyzja, wynik mówcy, detektora, cyfry) nigdy nie jest powodem.** Zła
  etykieta scenariusza do wyjątku nie należy.
- Wyniki podaje się z wykluczeniami i bez nich, z liczbą wykluczeń dla każdego powodu. Bez wykluczeń próba
  odrzucona przed oceną jest odmową dostępu; w miarach detektora i czasu jej nie ma, bo nie ma tych wartości.
- Nagrania bez głosu (zupełna cisza) serwer nie ocenia i nie zapisuje jako próby. W dzienniku ma ono wpis
  `no_audio` bez numeru próby: wchodzi do liczby wykluczeń, a nie do wyników „bez wykluczeń”, bo nie ma decyzji.
- Offline nie usuwa się żadnego klipu z powodu wyniku. Brakujące klipy wylicza się. Klip bez głosu, którego
  detektor nie może ocenić (serwer też by go nie ocenił), nie ma decyzji: podaje się liczbę takich klipów.
- Osoba, która wycofała zgodę, znika z danych i z liczby osób.

## 9. Czas odpowiedzi
Mediana, p95 i maksimum, bez prób oznaczonych `first_after_start`; te podaje się osobno, każdą z osobna.
Obok podaje się, tylko opisowo, czasy etapów (`receive_s`, `decode_s`, `wait_s`, `cm_s`, `asr_s`,
`speaker_s`) i czasy z przeglądarki: nagranie, żądanie, od końca nagrania do wyniku i **od kliknięcia
„Nagraj” do wyniku na ekranie**. Czas z przeglądarki nie wchodzi do decyzji ani do WN-09. Przeglądarka
wysyła go raz na próbę; dla prób bez niego podaje się liczbę braków. Publicznie podaje się liczbę prób dłuższych
niż 5 s oraz liczbę, medianę i maksimum prób `first_after_start`; lista pojedynczych prób z długością tekstu ASR i
czasem etapów zostaje lokalnie (punkt 10). Dla `replay_*` czas od kliknięcia obejmuje pracę
operatora, więc podaje się go osobno od `genuine`.
WN-09 ocenia się przez udział prób dłuższych niż 5 s, bo "p95 <= 5 s" i "najwyżej 5% prób trwa dłużej
niż 5 s" to to samo twierdzenie.

## 10. Publikacja
Do repo trafiają tylko metryki zbiorcze. Wyniki pojedynczych prób, wyniki pojedynczych osób (także pod
pseudonimem), modele i dziennik prób zostają lokalnie. Katalogi wyników tej serii mają przedrostek
`multi1_`, a `.gitignore` przepuszcza z nich tylko pliki o nazwach z listy `series_analysis.public_files`: metryki,
skrócony config, tabele i wykresy. Do plików publicznych skrypt nie może wpisywać wyników pojedynczych osób
ani identyfikatorów prób; sprawdza to przed zakończeniem pracy i w razie błędu usuwa te pliki.

**Wyjątek: `spk01`.** To autor pracy, który zgodził się na publikację swoich wyników zbiorczych. Podaje się je
osobno od wyniku głównego i bez wyników pojedynczych prób. Wyniku `spk01` nie łączy się z wynikiem innych osób
w jedną liczbę, a jego FAR podaje się tylko przy co najmniej 3 atakowanych kontach.

**Najmniejsza grupa.** Wynik grupy publikuje się, gdy ma ona co najmniej **3 nowe osoby**, a dopełnienie (nowe osoby
z próbami tej samej miary spoza grupy) jest puste albo też ma co najmniej 3. Program sprawdza **wszystkie
publikowane zestawienia łącznie**: z żadnej kombinacji ich sum i różnic nie może wyjść wynik 1 lub 2 osób.
Pierwszeństwo ma wynik główny; zestawienie, które łamie regułę, zostaje lokalnie. Przy mniej niż 3 nowych osobach
wynik główny też zostaje lokalnie. Reguła nie ukrywa wyniku skrajnego: "0 błędów w grupie" znaczy, że żadna
osoba nie miała błędu.

## 11. Ograniczenia
**Granice przy silnej korelacji.** Symulacja na wymyślonych próbach (nie wynik badań,
[`table.md`](../results/series_design/multi1_coverage_simulation/table.md)) z korelacją szacowaną z danych jak
w analizie, dla 3, 5 i 7 nowych osób. Podaje, jak często górna granica wypada poniżej prawdziwego odsetka; powinno to być
najwyżej 5%. Gdy prawdziwy odsetek jest równy progowi, za niska granica to błędna ocena "spełnione":
- korelacja błędów jednej osoby do 0,1: najwyżej 2,8%; przy 0,2 do 6,7%, przy 0,3 do 11,2%;
- WN-01 przy 7 osobach, gdy błędy zależą naraz od osoby i od atakowanego konta: 2,3% przy korelacji 0,1, ale
  **27,1% przy 0,2**. Z tego 19,9 punktu to serie **bez żadnego błędu**, w których korelacji nie da się oszacować
  i zostaje założone 0,1. To przypadek skrajny: przy FAR 5% o błędzie decyduje w tym modelu niemal wyłącznie para
  osoba-konto, która przechodzi prawie zawsze albo prawie nigdy;
- przy 3 osobach (a dla WN-01, WN-02, WN-07 i WN-09 także przy 5) granica często nie może zejść poniżej progu, więc 0% w tabeli nie
  świadczy o jakości reguły. Przy odsetku dwa razy większym od progu i korelacji 0,1 jest to najwyżej 3,2%, a dla WN-01
  z zależnością od osoby i konta 7,7%.

**Sprawdzona ostrzejsza reguła dla FAR, odrzucona** (też symulacja,
[`table.md`](../results/series_design/multi1_far_rule_comparison/table.md)): suma korelacji po osobie i po koncie,
`n / (1 + (m_o - 1) * r_o + (m_k - 1) * r_k)`, gdzie większa korelacja to `max(0,1; oszacowanie)`, a druga
`max(0; oszacowanie)`, nigdy poniżej obecnej granicy. Przy 7 osobach i korelacji 0,2 po osobie i koncie błędne oceny
WN-01 spadają tylko z 27,1% do 26,2%, a WN-02 zostają na 8,9%. Przy 5 osobach obu kryteriów nie da się spełnić
przy żadnej z reguł. Reguła z punktu 5 zostaje bez zmian.

Ocenę "spełnione", zwłaszcza WN-01 przy zerze lub kilku błędach, trzeba czytać razem z oszacowaną korelacją
i z granicą dla r = 0,2 (tabela 2 raportu).

Najwyżej 7 nowych osób, dobranych z dostępnych, jeden terminal i jeden operator, który zna scenariusz.
Podszywanie się bez naśladowania głosu. Brak syntezy mowy. Wyniki nie opisują całej populacji.

## 12. Rozstrzygnięcia z 2026-12-30
Zapisane **przed nagraniami** (nie było jeszcze ani jednego nagrania serii ani zamrożenia), przy pisaniu skryptu
analizy. Kryteria i progi bez zmian.

| Punkt | Rozstrzygnięcie | Powód |
|---|---|---|
| 2 | Próba należy do osoby mówiącej; konto `spk01` pozostaje celem ataków nowych osób | plan nie mówił tego wprost; tak policzono 1470 prób w `REQUIREMENTS.md` |
| 3 | Nieudane rejestracje: tylko nowe osoby, `undecodable` liczy się do 3 nagrań, wzorzec po trzecim nagraniu to nieudana rejestracja | "wszystkie osoby" było niejednoznaczne, a tych przypadków brakowało |
| 4.2, 10 | Wyniki zbiorcze `spk01` są publikowane, osobno | sprzeczność: 4.2 kazał je podać, a 10 zabraniał; `spk01` to autor pracy i wyraził zgodę |
| 4.3 | FAR i FRR według definicji z punktu 3, EER z samego wyniku mówcy | nie było wiadomo, czy próg dotyczy całego systemu, czy samego mówcy |
| 4.4 | `spk07` domyślnie nagrywa w różne dni | przy 1-2 osobach wyniku tej grupy nie wolno byłoby opublikować |
| 5 | Bootstrap jednostronny 95%; `m = Σm² / n` | porównywane granice muszą mieć ten sam poziom; po wykluczeniach liczby prób są nierówne |
| 6 | Kiedy "nie oceniano", ocena WN-05 i pierwszeństwo wyniku z wykluczeniami | plan podawał tylko przykład |
| 7 | Dane, urządzenia, kryterium wyboru, kolejność przy remisie, strona podziału `spk01` | plan nie ustalał ich, a po nagraniach byłby to wybór po znanych danych |
| 8 | Wykluczenie mimo `late = 1` tylko na podstawie obiektywnych danych z bazy | wygasła próba na własne konto zawyżałaby FRR, a przy ataku zaniżała FAR |
| 8 | Klip bez głosu nie ma decyzji | tak samo działa serwer |
| 11 | Wynik symulacji pokrycia granic wpisany do ograniczeń, reguła bez zmian | granice zakładają umiarkowaną korelację; trzeba to wiedzieć przed wynikami |
| 5, 11 | Reguła sumująca korelację po osobie i koncie (WN-01, WN-02) sprawdzona symulacją i odrzucona | zmniejsza błędne oceny WN-01 z 27,1% tylko do 26,2%; za wyraźną poprawę uznano z góry spadek co najmniej o połowę |
| 9, 10 | Pojedyncze wolne i pierwsze próby tylko lokalnie | sprzeczność: 9 kazał je wyliczyć, a 10 zabraniał podawać pojedyncze próby |
| 10 | Najmniejsza grupa 3 osób, sprawdzana łącznie; publiczne tabele i wykresy | wynik jednej osoby dałoby się policzyć przez odjęcie dwóch zestawień |

## 13. Zmiany narzędzi od 2026-12-30 do 2027-01-01, po próbach generalnych
Zapisane **przed nagraniem którejkolwiek nowej osoby i przed zamrożeniem**. Próby generalne obejmowały tylko
głos `spk01`, a ich dane nie wchodzą do serii. Zmieniły się programy do nagrywania, dziennik i wygląd raportu.
**Kryteria, progi, modele, miary i zasady wykluczania są bez zmian.**

| Co | Zmiana | Powód |
|---|---|---|
| Nagrywanie klipów i odtworzeń | mikrofon otwiera się przed odliczaniem, a sygnał do mówienia lub odtwarzania pojawia się dopiero po odebraniu próbek; dźwięk sprzed sygnału jest odrzucany; długość i format klipu bez zmian | sygnał pojawiał się przed startem mikrofonu i początek pierwszego klipu mógł zostać ucięty |
| Zamykanie mikrofonu i głośnika (2026-12-31) | strumień dźwięku kończy się sam po zebraniu próbek, a każdy krok urządzenia ma limit czasu; odtwarzanie i nagrywanie to dwa osobne strumienie; długość i format klipu bez zmian | przerwanie działającego strumienia z zewnątrz zawiesiło test mikrofonu |
| Ostrzeżenie o brzegu klipu | program zgłasza głośny dźwięk w pierwszych lub ostatnich 0,2 s, zanim operator przyjmie klip; niczego nie odrzuca | ucięty klip da się powtórzyć tylko przed przyjęciem. Ostrzeżenie zależy wyłącznie od głośności, nigdy od wyniku mówcy, cyfr ani detektora |
| Dziennik prób na żywo | pokazuje numer, godzinę, scenariusz i konto próby, bez wyniku; ostrzega o zaległych wpisach; `expired` przy próbie z numerem pochodzi tylko z bazy | powód dało się przypisać niewłaściwej próbie. Zasady z punktu 8 są te same |
| Wykres progów i tabele Word | czerń i biel, podpisane linie, próg z configu; poprawione szerokości kolumn i przypisy | czytelność w druku; liczby są te same |
| Kontrola danych osób w plikach publicznych | wykresy sprawdza się po rozpakowaniu ich tekstu i metadanych, a nie po skompresowanych bajtach | przypadkowe bajty mogły wyglądać jak identyfikator osoby i usunąć poprawne pliki |
| Dzień odtworzeń (2027-01-01) | odtworzenia mogą powstać innego dnia niż sesja 2: program ostrzega i podaje obie daty, zamiast odmawiać. Ten sam dzień to zalecenie, ten sam pokój nadal obowiązuje. Raport podaje liczbę takich odtworzeń, bez dat i osób i bez oceny | odtworzenia robi operator bez uczestnika, a sesja kończąca się późno blokowała je po północy. **Możliwy wpływ:** innego dnia tło i ustawienie mogą być inne niż w klipach źródłowych, a wynik detektora może od nich zależeć, więc APCER może wyjść wyższy albo niższy. Nowy trening (punkt 7) mógłby częściowo uczyć się dnia |
| Dokończenie sesji (2027-01-01) | rozpoczętą sesję można dokończyć innego dnia, z ostrzeżeniem; sesji 1 nie można uzupełniać po rozpoczęciu sesji 2 | jak wyżej. Przerwa (co najmniej 3 godziny) i typ dnia liczą się tak samo: od ostatniego klipu sesji 1 do pierwszego klipu sesji 2 |
| Głośnik Bluetooth (2027-01-01) | w serii jest połączony z telefonem i puszczany ręcznie, w pierwszym korpusie sterował nim komputer | bliższe atakowi, który jest możliwy bez dostępu do komputera. **Możliwy wpływ:** detektor uczył się na odtworzeniach sterowanych z komputera, więc inne źródło sygnału może zmienić APCER dla tego urządzenia |
| Kontrola odtworzeń (2027-01-01) | zanim operator przyjmie odtworzenie, program porównuje jego dźwięk z klipami źródłowymi sesji i ostrzega o złym klipie, braku wyraźnego dopasowania oraz brakującym początku lub końcu mowy. Niczego nie odrzuca i nie pokazuje żadnej miary. Ustawienia są w `own_corpus.replay.check` | pomyłkę klipu i początek ucięty przez usypiający głośnik da się naprawić tylko przed przyjęciem. Porównanie nie używa modelu mówcy, rozpoznawania cyfr ani detektora, a powtarza się tylko z powodu złego klipu, ucięcia lub zakłócenia. **Możliwy wpływ:** w pierwszym korpusie takiej kontroli nie było, więc uciętych odtworzeń może być w serii mniej niż w danych, na których uczył się detektor |
