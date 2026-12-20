# Sažetak ML dijela projekta – Marko Bosanac

Grana: `models-knn-rf-mlp`

## 1. Implementacija i treniranje modela

Na postojeći sustav za treniranje i evaluaciju dodao sam
četiri nova algoritma:

- k-Nearest Neighbors (kNN)
- Random Forest (RF)
- Gradient Boosting (GB)
- Multilayer Perceptron (MLP)

Zajedno s postojećim linearnim modelima imamo pet različitih
pristupa za svaku od tri ciljne varijable, čime pokrivamo
profesorov zahtjev za podešavanje najmanje pet algoritama.

Za svaki model proveo sam optimizaciju hiperparametara pomoću
GridSearchCV i TimeSeriesSplit s pet vremenskih podjela.

Zadržao sam postojeću podjelu podataka, standardizaciju unutar
Pipelinea i evaluacijske metrike kako bi usporedba svih modela
bila provedena pod jednakim uvjetima.

## 2. Rezultati i odabir najboljih modela

Najbolji modeli odabrani su prema rezultatima na validacijskom
skupu. Za temperaturu i vjetar korišten je najmanji MAE,
a za kišu najveći ROC-AUC.

| Predviđanje | Odabrani model | Validacija | Test |
|---|---|---:|---:|
| Temperatura (MAE) | MLP | 1,79 °C | 1,83 °C |
| Vjetar (MAE) | Random Forest | 4,80 km/h | 3,98 km/h |
| Kiša (ROC-AUC) | Gradient Boosting | 0,7858 | 0,8359 |
| Kiša (F1) | Gradient Boosting | 0,5547 | 0,5864 |

U odnosu na persistence baseline na testnom skupu ostvareno je:

- 10,09 % smanjenje MAE za temperaturu.
- 10,19 % smanjenje MAE za vjetar.
- Poboljšanje ROC-AUC za kišu s 0,6828 na 0,8359.
- Poboljšanje F1 za kišu s 0,5170 na 0,5864.

Zagreb i Lisabon korišteni su za testiranje generalizacije
na gradove koje modeli nisu vidjeli tijekom treniranja.

Svi rezultati i najbolji hiperparametri nalaze se u `results/`.

## 3. Rješavanje neuravnoteženosti klasa

U trening skupu imamo 72,89 % dana bez kiše i 27,11 % dana
s kišom. Zbog toga sam implementirao i usporedio dvije metode:

- Dodjeljivanje težina klasama (class_weight="balanced").
- Optimizaciju klasifikacijskog praga na validacijskom skupu.

Za odabrani Gradient Boosting optimalni prag iznosi 0,21.
Time je testni F1 poboljšan s 0,4880 na 0,5864.

Eksperimenti se nalaze u `src/rain_balance.py`.

## 4. Spremanje modela i priprema za servise

Implementirao sam spremanje svih 15 treniranih Pipelineova
te automatski odabir najboljeg modela za svaki zadatak.

Za buduće FastAPI servise spremne su sljedeće datoteke:

| Datoteka | Sadržaj |
|---|---|
| models/temp.joblib | MLP za temperaturu |
| models/wind.joblib | Random Forest za vjetar |
| models/rain.joblib | Gradient Boosting za kišu |
| models/rain_threshold.json | Optimalni prag za kišu (0,21) |

Svaki Pipeline sadrži StandardScaler i trenirani model.
Svi modeli očekuju istih 31 ulaznih značajki u redoslijedu
koji vraća funkcija feature_columns().

Provjerio sam ponovno učitavanje svih spremljenih modela.
Svih 30 provjera podudaranja validacijskih i testnih metrika
uspješno je prošlo.

Za servis kiše potrebno je koristiti predict_proba() za
dobivanje vjerojatnosti i usporediti je sa spremljenim
pragom za dobivanje binarne predikcije.

## 5. Literatura i statistička analiza

Dodao sam `docs/literature.md` sa šest znanstvenih izvora,
DOI poveznicama i objašnjenjem njihove povezanosti s projektom.

U `notebooks/inferential_statistics.ipynb` implementirao sam:

- Kruskal-Wallis test za usporedbu temperature između gradova.
- Analizu vremenske autokorelacije.
- Chi-square test za povezanost kiše danas i sutra.
- Cramérov V i izračun uvjetnih vjerojatnosti.
- Mann-Whitney U test za usporedbu vjetra zimi i ljeti.
- Izračun veličine učinka.
- Moving Block Bootstrap s 5000 ponavljanja.
- 95-postotne intervale pouzdanosti i analizu osjetljivosti.

Zanimljivi rezultati analize:

- Nakon kišnog dana vjerojatnost kiše sutra iznosi 50,62 %,
  a nakon suhog dana 17,72 %.
- Ljetni medijan maksimalne brzine vjetra veći je za
  1,85 km/h od zimskog.
- Bootstrap interval pouzdanosti te razlike iznosi
  [1,00, 2,50] km/h za sedmodnevne blokove.

U notebooku su dokumentirana ograničenja zbog vremenske
i prostorne ovisnosti meteoroloških podataka.

## 6. Što još trebamo napraviti

- Dogovoriti API ugovor i format ulaznih i izlaznih JSON podataka.
- Implementirati tri FastAPI servisa.
- Osigurati generiranje svih 31 značajki za nove predikcije.
- Povezati servise s klijentskom aplikacijom.
- Implementirati bazu podataka i testiranje.
- U završnom izvještaju dokumentirati ograničenje
  TimeSeriesSplita zbog mogućeg dijeljenja istog datuma
  između treninga i validacije unutar pojedinih podjela.

Također sam ažurirao README.md i requirements.txt.

Modeli su spremljeni i spremni za integraciju nakon dogovora
oko API ugovora. Nema potrebe ponovno ih trenirati za početak
implementacije servisa.
