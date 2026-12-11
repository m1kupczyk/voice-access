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
ani udostępniane podmiotom trzecim.

## 2. Co jest nagrywane
- swobodna wypowiedź (rejestracja głosu),
- odczytywane losowe ciągi cyfr,
- w co najmniej dwóch sesjach w różnych dniach,
- dodatkowo: ponowne nagranie odtworzonych klipów przez różne urządzenia
  (badanie ataków powtórzeniowych).

Głos jest daną biometryczną, czyli szczególną kategorią danych osobowych w rozumieniu RODO
(art. 9). Podstawą przetwarzania jest niniejsza wyraźna zgoda.

## 3. Przechowywanie
- Surowe nagrania audio przechowywane są wyłącznie lokalnie, na komputerze osoby prowadzącej
  badanie. Nie są publikowane, wysyłane do usług zewnętrznych ani udostępniane nikomu.
- Do wyników i prototypu systemu trafiają wyłącznie embeddingi (wektory liczbowe
  wyznaczone z nagrań) oraz zagregowane metryki, oznaczone pseudonimowym identyfikatorem.
- W pracy i repozytorium nie pojawiają się imię, nazwisko ani inne dane identyfikujące.

## 4. Okres przechowywania i usunięcie
Nagrania i embeddingi są przechowywane do zakończenia pracy (obrony), nie dłużej niż do
dnia ____________________, a następnie usuwane.

## 5. Prawo do wycofania zgody
Zgodę można wycofać w dowolnym momencie, bez podawania przyczyny i bez negatywnych
konsekwencji. Wycofanie powoduje usunięcie nagrań (w tym nagrań odtworzonych), wpisów
w indeksie nagrań i embeddingów danej osoby. Wycofanie zgody nie wpływa na zgodność
z prawem przetwarzania przed jej wycofaniem; metryki zagregowane opublikowane wcześniej
nie zawierają danych pozwalających na identyfikację.

Przysługuje również prawo dostępu do danych, ich sprostowania i usunięcia oraz prawo
wniesienia skargi do Prezesa Urzędu Ochrony Danych Osobowych.

## 6. Kontakt (administrator danych)
Imię i nazwisko: ____________________________________

Kontakt: ____________________________________

## 7. Oświadczenie
Oświadczam, że zapoznałam/zapoznałem się z powyższymi informacjami i dobrowolnie wyrażam
zgodę na nagranie mojego głosu i przetwarzanie nagrań w opisanym celu.

Imię i nazwisko uczestnika: ____________________________________

Data: ____________________

Podpis: ____________________________________
