# Bezpieczeństwo prototypu: wzorce głosu i PIN

Opis zabezpieczeń, ich granic i czynności operatora. Zasady logowania: [`PLAN.md`](../PLAN.md), sekcja 8.

## 1. Szyfrowanie wzorców głosu

Każdy wzorzec i każda próbka czekająca we wniosku to osobny szyfrogram AES-256-GCM (biblioteka
`cryptography`, losowy nonce 96 bitów). Szyfrogram jest związany z przeznaczeniem (wzorzec albo wniosek),
kontem, modelem i liczbą wymiarów. Przy zatwierdzeniu wniosku próbka jest odszyfrowywana i szyfrowana
ponownie jako wzorzec konta. Kod: `src/api/template_crypto.py`.

### Przed czym chroni
- Ktoś dostanie plik bazy lub jego kopię **bez klucza**: nie odczyta wzorców.
- Ktoś z dostępem do zapisu w bazie podstawi swój wzorzec na cudze konto albo przeniesie próbkę z wniosku
  do wzorców: odczyt kończy się błędem 500, próba nie jest oceniana i nie liczy się jako nieudana.
- Uszkodzenie lub zmiana wzorca: wykryte, bez cichego użycia złych danych.

### Przed czym nie chroni
- Ktoś ma jednocześnie bazę i klucz, np. działa na koncie tego samego użytkownika komputera.
- Odczyt pamięci działającego serwera: klucz i wzorce są tam jawne.
- **Reszta bazy jest jawna**: nazwy kont, próby z wynikami, dziennik rejestracji, `audit_log`. Hasła i PIN-y
  są zapisane jako skróty argon2id.
- Usunięcie wzorca, przywrócenie starszego wzorca **tego samego konta** albo zmiana innych pól bazy, np.
  skrótu PIN-u.
- Nagrania w `data/raw/`: nie są szyfrowane przez ten program. Chroni je tylko szyfrowanie dysku (FileVault).
- Ślady sprzed migracji: kopia bazy zrobiona przy migracji, starsze bazy, migawki Time Machine, zwolnione
  bloki dysku.

### Klucz
- Plik `api.template_encryption.key_file` (domyślnie `~/.config/voice-access/template.key`), prawa 0600,
  poza repo i poza bazą. Tworzy go `python -m src.api.admin init-key`; istniejącego nigdy nie nadpisuje.
- Baza pamięta tylko identyfikator klucza. Przy złym lub brakującym kluczu serwer nie wystartuje.
- **Kopia klucza**: na nośniku offline (np. pendrive lub wydruk w zamkniętej szafie), **nie w chmurze** i
  **osobno od kopii bazy**. Kto ma obie rzeczy, ma wzorce. Wyklucz katalog klucza z kopii, które obejmują
  też bazę: `tmutil addexclusion ~/.config/voice-access`.
- Sprawdzenie kopii: porównaj ją z oryginałem poleceniem `cmp`; nie wklejaj klucza do czatu ani notatek.
- **Utrata klucza jest nieodwracalna**: wzorców nie da się odzyskać. Trzeba odłożyć starą bazę, utworzyć
  nowy klucz i nową bazę i zarejestrować wszystkich od nowa. Wyniki prób w starej bazie nadal można
  odczytać (`src.eval.live_stats`), bo nie są szyfrowane. W trakcie serii `multi1` oznacza to utratę testu
  na żywo osób, które nie zakończyły sesji 2.
- Wyciek klucza: utwórz nowy klucz i zarejestruj wszystkich od nowa; zmiany klucza w miejscu nie ma.
- Próba generalna ma **osobny klucz**: config z tą samą bazą lub tym samym kluczem co `config.yaml` jest
  odrzucany.

### Migracja starej bazy
Zatrzymaj serwer, potem:
```
python -m src.api.admin init-key
python -m src.api.admin encrypt-db
```
Program robi sprawdzoną kopię `<nazwa>.plaintext-<czas>.db` obok bazy, szyfruje w jednej transakcji,
odczytuje każdy wzorzec z powrotem i czyści wolne strony (`VACUUM`). Po przerwaniu wystarczy uruchomić go
ponownie; do tego czasu serwer odmawia startu. **Kopia zawiera jawne wzorce i program jej nie usuwa**: zrób
to sam, gdy potwierdzisz, że zaszyfrowana baza działa.

## 2. PIN omija biometrię

Po `voice_max_attempts` (3) odrzuconych próbach głosowych system prosi o PIN. Nieudane próby może wywołać
każdy, kto zna login, dowolnym nagraniem. Wynika z tego:
- **Kto zna login i PIN, wchodzi bez głosu.** Próg mówcy, cyfry i detektor odtworzeń go nie zatrzymują.
  FAR i APCER z badań opisują tylko drogę głosową, a nie cały system z PIN-em. Trzeba to podać przy wynikach.
- PIN można podejrzeć albo zgadywać. Po 3 błędnych PIN-ach konto jest zablokowane na `lock_minutes` (15),
  potem cykl zaczyna się od nowa, czyli najwyżej 288 prób na dobę:

| PIN losowy | Szansa trafienia na dobę | Połowa wszystkich PIN-ów |
|---|---|---|
| 4 cyfry | 2,88% | ok. 17 dni |
| 6 cyfr | 0,029% | ok. 4 lata i 9 miesięcy |

  To rachunek z ustawień domyślnych, a nie pomiar. Ludzie nie wybierają PIN-ów losowo, więc prawdziwe
  ryzyko jest większe; reguły odrzucające proste PIN-y zmniejszają je tylko częściowo.
- Ta sama droga pozwala zablokować cudze konto.

Domyślne minimum dla nowych PIN-ów to **6 cyfr**. Krótsze, ustawione wcześniej, nadal działają do zmiany.

### Słabe PIN-y
Nowy PIN nie może być jedną powtórzoną cyfrą, ciągiem kolejnych cyfr ani PIN-em z krótkiej listy popularnych
(`auth.pin` w `config.yaml`). Listę dobrano ręcznie: powtarzane grupy, wzory z klawiatury i okrągłe liczby,
6-8 cyfr. To nie jest ranking częstości, więc nie wyłapie wszystkich łatwych PIN-ów, np. dat urodzenia.
Panel podaje, która reguła odrzuciła PIN. Reguły działają przy ustawianiu i zmianie PIN-u; wcześniejsze
PIN-y nadal działają.

### Co wolno po PIN-ie
Sesja otwarta PIN-em jest krótsza i słabsza niż po głosie. Wymusza to serwer (odpowiedź 403), a panel
wyjaśnia dlaczego:
- trwa 5 minut (`auth.session.pin_ttl_minutes`), nigdy dłużej niż sesja po głosie;
- nie pozwala zmienić PIN-u: kto poznał PIN, nie przejmie konta na stałe. Odmowa pada przed sprawdzeniem
  obecnego PIN-u, więc niczego nie zlicza;
- nie pozwala składać wniosków o próbkę ani o ponowną rejestrację.

Zostaje podgląd konta i historii logowań. Kto nie może zalogować się głosem, zgłasza się do administratora,
który ustawia nowy PIN albo rejestruje głos od nowa. To ogranicza **skutki** poznania PIN-u, a nie samo
wejście: PIN nadal omija biometrię.

### Dalszy rozwój (niewdrożone)
1. Po 3 wejściach PIN-em pod rząd bez udanego logowania głosem: konto odblokowuje administrator. Ogranicza
   stałe korzystanie z poznanego PIN-u. Koszt: osoba z trwałym problemem z głosem (np. chrypka) częściej
   potrzebuje administratora.
2. Po drugiej blokadzie z rzędu bez udanego logowania: blokada do odblokowania przez administratora.
   Ogranicza zgadywanie PIN-u. Koszt: łatwiej złośliwie zablokować cudze konto.

Dla serii `multi1` nie ma to znaczenia, bo próby na żywo idą trybem testowym, bez PIN-u.

## 3. Nagranie bez głosu

Zupełna cisza (np. wyciszony mikrofon) albo nagranie, w którym detektor nie znajduje żadnej ramki mowy, dostaje
odpowiedź 400 z komunikatem, co sprawdzić. To nie jest próba: nic nie trafia do tabeli `attempts` i nic
nie dolicza się do limitu prób głosowych. Wyzwanie jest jednak zużyte i trzeba pobrać nowe cyfry. Atakujący
nic na tym nie zyskuje, bo nie dostaje żadnej oceny głosu. Sam szum mikrofonu to nie jest zupełna cisza: takie
nagranie jest oceniane, zapisywane i liczone jak każda próba.
