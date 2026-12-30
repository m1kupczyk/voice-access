# Formularz zgody na nagranie i przetwarzanie głosu

**Projekt:** System kontroli dostępu oparty na biometrii głosowej (praca inżynierska)

**Pseudonimowy identyfikator mówcy:** `spk____` (nadaje osoba prowadząca nagrania)

> Szablon. Wypełniony i podpisany egzemplarz przechowywany jest wyłącznie w formie papierowej
> lub offline, nigdy w repozytorium. Powiązanie imienia i nazwiska z identyfikatorem `spkNN`
> znajduje się tylko w prywatnym arkuszu kluczy poza repozytorium.

## 1. Cel
Nagrania głosu są wykorzystywane wyłącznie do badań w ramach pracy inżynierskiej:
weryfikacja mówcy, rozpoznawanie wypowiadanych cyfr oraz wykrywanie ataków
powtórzeniowych (odtworzenie nagrania). Dane nie są wykorzystywane w innym celu
ani udostępniane podmiotom trzecim. W badaniu biorą udział wyłącznie osoby pełnoletnie.

## 2. Co jest nagrywane
- swobodna wypowiedź (rejestracja głosu),
- odczytywane losowe ciągi cyfr,
- w dwóch sesjach: w różne dni albo tego samego dnia z przerwą co najmniej 3 godzin
  (łącznie ok. 1,5 godziny),
- część nagrań innym mikrofonem albo w innym pomieszczeniu,
- dodatkowo: ponowne nagranie odtworzonych klipów przez różne urządzenia
  (badanie ataków powtórzeniowych).

## 2a. Próby na żywo i podszywanie się
- W systemie powstaje konto pod pseudonimowym identyfikatorem, a w bazie zapisywany jest wzorzec
  głosu (wektor liczb wyznaczony z nagrania). System nie zapisuje dźwięku z prób.
- Uczestnik loguje się głosem na swoje konto, także z celowo błędnymi cyframi.
- Uczestnik próbuje zalogować się na konta innych uczestników, a inni uczestnicy próbują zalogować się
  na jego konto. Wszyscy mówią własnym głosem i znają tylko pseudonimowe identyfikatory.
- Nagrania głosu uczestnika, w tym odczyt bieżących cyfr nagrany telefonem, są odtwarzane, aby sprawdzić,
  czy system je odrzuci.
- Dla każdej próby zapisywane są: identyfikatory, godzina, rozpoznany tekst, wyniki liczbowe, decyzja i
  czasy poszczególnych etapów.
- Dla każdego nagrania rejestracyjnego zapisywany jest wynik kontroli jakości (bez dźwięku). Jeśli trzy
  nagrania zostaną odrzucone, konto nie powstaje; uczestnik może dalej brać udział w pozostałych częściach.

Głos jest daną biometryczną, czyli szczególną kategorią danych osobowych w rozumieniu RODO
(art. 9). Podstawą przetwarzania jest niniejsza wyraźna zgoda.

## 3. Przechowywanie
- Surowe nagrania audio przechowywane są wyłącznie lokalnie, na komputerze osoby prowadzącej
  badanie. Nie są publikowane, wysyłane do usług zewnętrznych ani udostępniane nikomu.
- Wzorce głosu są w bazie zaszyfrowane; klucz jest przechowywany osobno. Same nagrania nie są szyfrowane
  przez program.
- Wzorce głosu, wyniki pojedynczych prób i modele wyuczone na nagraniach również pozostają wyłącznie
  na tym komputerze.
- **Do publicznego repozytorium i pracy trafiają tylko metryki zbiorcze** (np. odsetek błędów dla całej
  grupy, liczba osób i prób). Nie ma w nich nagrań, wzorców głosu, wyników pojedynczych prób ani wyników
  przypisanych do pojedynczego uczestnika, nawet pod pseudonimem. Wynik grupy podaje się tylko wtedy, gdy
  nie da się z niego wyliczyć wyniku jednej lub dwóch osób.
- **Wyjątek: autor pracy (`spk01`).** Jego wyniki zbiorcze są publikowane osobno, pod tym identyfikatorem i bez
  wyników pojedynczych prób. Wyjątek nie dotyczy żadnego innego uczestnika.
- Na czas odtworzeń klipy są kopiowane na telefon i tablet osoby prowadzącej badanie, bez użycia chmury,
  i usuwane z nich tego samego dnia.
- W pracy i repozytorium nie pojawiają się imię, nazwisko ani inne dane identyfikujące.

## 4. Okres przechowywania i usunięcie
Dane są przechowywane do zakończenia pracy (obrony), nie dłużej niż do
dnia ____________________, a następnie trwale usuwane. Usunięcie obejmuje:
- nagrania, odtworzenia i nagrania odrzucone, jeśli zostały zapisane (odrzucone zwykle nie są zapisywane),
- wzorce głosu, konto i zapis prób w bazie, także prób na konta innych osób,
- wyniki pojedynczych prób i modele wyuczone na nagraniach,
- wszystkie kopie: kopie bazy i indeksu, kopie zapasowe, pliki na telefonie i tablecie.

Pliki są kasowane z dysku i urządzeń, a baza jest po usunięciu wpisów porządkowana tak, aby nie zostały
w niej resztki danych. Metryki zbiorcze pozostają opublikowane.

## 5. Prawo do wycofania zgody
Zgodę można wycofać w dowolnym momencie, bez podawania przyczyny i bez negatywnych
konsekwencji, także w trakcie sesji. Wycofanie powoduje usunięcie wszystkich danych danej osoby
wymienionych w punkcie 4, najpóźniej w ciągu 7 dni. Wycofanie zgody nie wpływa na zgodność
z prawem przetwarzania przed jej wycofaniem. Metryk zbiorczych opublikowanych wcześniej nie da się
usunąć z historii publicznego repozytorium; nie zawierają one danych przypisanych do osoby.

Przysługuje również prawo dostępu do danych, ich sprostowania i usunięcia oraz prawo
wniesienia skargi do Prezesa Urzędu Ochrony Danych Osobowych.

## 6. Kontakt (administrator danych)
Imię i nazwisko: ____________________________________

Kontakt: ____________________________________

## 7. Oświadczenie
Oświadczam, że zapoznałam/zapoznałem się z powyższymi informacjami i dobrowolnie wyrażam
zgodę (proszę zaznaczyć):

- [ ] Mam ukończone 18 lat.
- [ ] Zgadzam się na nagranie mojego głosu, odtwarzanie tych nagrań i ich przetwarzanie w opisanym celu.
- [ ] Zgadzam się na utworzenie wzorca mojego głosu w bazie i na próby na żywo, w tym próby podszywania
      się opisane w punkcie 2a.
- [ ] Wiem, że metryki zbiorcze trafią do publicznego repozytorium.
- [ ] *(tylko autor pracy, `spk01`)* Zgadzam się na publikację moich wyników zbiorczych, podanych osobno.

Imię i nazwisko uczestnika: ____________________________________

Data: ____________________

Podpis: ____________________________________
