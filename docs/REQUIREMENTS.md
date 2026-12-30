# Wymagania

Kryteria ilościowe ustalono **po pierwszej serii badań** (korpus `spk01`, testy na żywo 1 i 2) i **przed
serią `multi1`**. Znane wyniki, które mogły wpłynąć na progi, są podane w uzasadnieniach. Po nagraniach
progów się nie zmienia. Definicje miar i sposób liczenia: [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md).

## Wymagania funkcjonalne

| ID | Wymaganie | Sprawdzenie |
|---|---|---|
| WF-01 | Administrator rejestruje użytkownika na podstawie swobodnej mowy; zbyt krótka mowa jest odrzucana | `test_enroll_speech_too_short_422` |
| WF-02 | Każda próba dostaje losowe wyzwanie z 4 różnych cyfr, jednorazowe i ważne 60 s | `test_challenge_expiry`, `test_challenge_reuse`, `test_challenge_bound_to_user` |
| WF-03 | Dostęp wymaga jednocześnie zgodnych cyfr, wyniku mówcy nie niższego niż próg i zgody detektora odtworzeń | `test_wrong_digits`, `test_impostor_rejected`, `test_replay_detector_rejects`; blok `wrong_digits` na żywo |
| WF-04 | Po wyczerpaniu prób głosowych system wymaga PIN-u, a po błędnych PIN-ach blokuje konto; sesja po PIN-ie jest krótka i ograniczona | `test_full_flow_voice_fails_then_pin`, `test_pin_fails_lock_then_admin_unlock`, `test_pin_session_is_limited` |
| WF-05 | System nie zapisuje dźwięku; przechowuje tylko wzorce głosu i wyniki prób | `test_no_audio_written` |
| WF-06 | Każda oceniona próba jest zapisana z wynikami trzech kontroli, progami i czasem odpowiedzi | `test_reject_reasons_logged`, `test_admin_attempts_and_stats` |
| WF-07 | Usunięcie użytkownika usuwa jego wzorce i próby na jego konto | `test_delete_user`, `test_admin_delete_warns_cascade` |
| WF-08 | Odmowa dostępu nie ujawnia użytkownikowi, która kontrola zawiodła, ani wyników liczbowych | `test_login_responses_have_no_scores`, `test_generic_errors_hide_accounts` |

## Wymagania niefunkcjonalne

| ID | Miara | Kryterium |
|---|---|---|
| WN-01 | FAR offline (z nagrań) | <= 5% |
| WN-02 | FAR na żywo | <= 10% |
| WN-03 | FRR offline | <= 10% |
| WN-04 | FRR na żywo | <= 10% |
| WN-05 | APCER offline, najgorsze urządzenie | <= 10% |
| WN-06 | APCER detektora, odtworzenie bieżącego wyzwania | <= 20% |
| WN-07 | Ataki z odtworzeniem bieżącego wyzwania wpuszczone przez cały system | <= 10% |
| WN-08 | BPCER offline | <= 10% |
| WN-09 | Czas odpowiedzi, p95 | <= 5 s |

Każde kryterium ma jeden z czterech wyników: **spełnione** (górna granica przedziału mieści się w progu),
**nie wykazano** (mieści się tylko wynik punktowy), **niespełnione** (wynik punktowy przekracza próg) albo
**nie oceniano** (za mało danych; reguła w planie analizy, punkt 6).

### Uzasadnienie
Progi to decyzje projektowe dla prototypu, a nie wartości z normy.
- **WN-01.** Napastnik zna login i czyta właściwe cyfry. Przy 3 próbach głosowych i niezależnych błędach
  FAR 5% daje najwyżej ok. 14% szans na wejście przed przejściem na PIN. To dużo jak na wdrożenie, ale
  ostrzejszego progu ta seria nie może wykazać (patrz niżej).
- **WN-02.** Kontrola zgodności działającego systemu z wynikiem offline. Próg jest łagodniejszy, bo prób
  jest mało. Ten test **nie służy** do wykazania FAR <= 5%.
- **WN-03, WN-04.** Przy FRR 10% i niezależnych błędach 3 nieudane próby pod rząd zdarzają się raz na
  1000. Znane wcześniej: 1 odrzucenie na 30 prób offline i 1 na 21 na żywo.
- **WN-05.** Odtworzenie ma do pokonania jeszcze cyfry i mówcę, więc detektor nie musi być jedyną obroną.
  Decyduje najgorsze urządzenie, bo napastnik wybiera sprzęt. Znane wcześniej: 0 na 62 dla tabletu.
- **WN-06.** Najsilniejszy badany atak: cyfry są poprawne, a głos prawdziwy. Znane wcześniej: detektor
  przyjął 2 z 20, stąd próg łagodniejszy niż w WN-05.
- **WN-07.** Liczy się skutek, czyli wejście do systemu. Atak wymaga nagrania ofiary czytającej bieżące
  cyfry w ciągu 60 s. Znane wcześniej: system wpuścił 1 z 20.
- **WN-08.** Detektor nie może sam zużyć całego limitu z WN-03. Znane wcześniej: 0 na 31.
- **WN-09.** Użytkownik czeka przy wejściu. Znane wcześniej: mediana 1,77 s, p95 4,73 s i maksimum
  12,76 s w teście 2 (`latency_s` w `results/live/test2/attempts.csv`); maksimum to pierwsza próba po starcie serwera, liczona teraz osobno.
  Dłuższe niż 5 s były jeszcze dwie próby, obie po przerwie, ale z **różnych przyczyn**. Dźwięku z prób się nie
  zapisuje, więc można tylko odtworzyć podobne warunki (`results/slow_attempts/pre_multi1_short/`):
  - **Test 1, nr 23 (6,31 s): zapętlenie ASR.** Whisper powtórzył jedną frazę, razem 378 znaków. Nagranie
    z korpusu, które wywołuje takie samo zapętlenie (364 znaki), trwa 5,79 s zamiast 1,39 s (mediany z 8 prób
    bez przerw). Przerwa nie jest do tego potrzebna.
  - **Test 2, nr 27 (10,42 s): przyczyna nieustalona, hipoteza swapu.** Tekst miał 8 znaków, więc to nie
    zapętlenie. Podczas przerwy system wyrzuca modele z pamięci: po 47 s zostawało najmniej 10 MB z ponad
    1 GB. Próba po takiej przerwie trwała jednak 1,88 s (mediana z 5, najdłuższa 2,31 s) wobec 1,35 s
    zaraz po niej, a z dysku odczytano najwyżej 68 MB. Kierunek się zgadza, skala nie: 10 s nie odtworzono.

  Modele są teraz rozgrzewane przy starcie serwera (pierwsza próba 1,60 s zamiast 2,71 s, po jednym
  pomiarze). Zapętlenia nie usunięto, bo zmieniłoby to działanie ASR. Próg zostaje bez zmian. WN-09
  dopuszcza zero prób dłuższych niż 5 s, więc jedno zapętlenie wystarczy, by kryterium nie było spełnione;
  realny wynik to "nie wykazano".

### Czy liczba prób pozwala wykazać kryterium
Górna granica przy **zerze błędów** dla 7 nowych osób oraz największa liczba błędów, przy której kryterium
jest jeszcze spełnione (korelacja 0,1). Źródło: `results/series_design/multi1_design/`, komenda
`python -m src.eval.criteria --run-id multi1_design`; pełna tabela dla 2-7 osób jest w `table.md`.

| ID | Próg | Próby | r = 0,05 | r = 0,1 | r = 0,2 | Dopuszczalne błędy | 5 nowych osób, r = 0,1 |
|---|---|---|---|---|---|---|---|
| WN-01 | 5% | 1470 | 2,3% | 4,4% | 8,4% | 5 | 6,2%, nie da się |
| WN-02 | 10% | 63 | 6,4% | 8,2% | 11,6% | 0 | 11,3%, nie da się |
| WN-03 | 10% | 210 | 3,4% | 5,4% | 9,2% | 5 | 7,5%, do 2 błędów |
| WN-04 | 10% | 140 | 4,1% | 6,0% | 9,8% | 3 | 8,3%, tylko 0 błędów |
| WN-05 | 10% | 140 na urządzenie | 4,1% | 6,0% | 9,8% | 3 na urządzenie | 8,3%, tylko 0 błędów |
| WN-06 | 20% | 70 | 6,0% | 7,8% | 11,3% | 5 | 10,8%, do 3 błędów |
| WN-07 | 10% | 70 | 6,0% | 7,8% | 11,3% | 0 | 10,8%, nie da się |
| WN-08 | 10% | 210 | 3,4% | 5,4% | 9,2% | 5 | 7,5%, do 2 błędów |
| WN-09 | 5% | 343 | 2,9% | 4,9% | 8,8% | 0 | 6,8%, nie da się |

- Przy **2 nowych osobach** (minimum 3 razem ze `spk01`) nie da się wykazać żadnego kryterium, a przy 3
  tylko WN-06.
- WN-01 i WN-02 przy r = 0,2 są nie do wykazania nawet przy 7 osobach i zerze błędów; to samo dotyczy
  WN-07 i WN-09.
- WN-02, WN-07 i WN-09 dopuszczają **zero** błędów. Przy znanych wynikach (1 z 20 w WN-07) najbardziej
  prawdopodobny wynik WN-07 to "nie wykazano". Dla WN-03 i WN-04 to też realny wynik.
- Więcej prób tych samych osób niewiele da: przy korelacji 0,1 jedna osoba wnosi najwyżej równowartość
  10 niezależnych prób. FAR <= 1% wymagałby ok. 300 niezależnych prób, czyli ok. 30 osób.
- Jeśli korelacja oszacowana z danych przekroczy 0,1, granice wzrosną i ocena może się pogorszyć.
