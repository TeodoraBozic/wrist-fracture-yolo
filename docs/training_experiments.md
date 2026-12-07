# Faza 4 — eksperimentalna infrastruktura

Implementacija je pripremljena za YOLO11-S/M/L. Nije pokrenut nijedan trening, uključujući probni. Postojeća priprema podataka i notebookovi 01–04 nisu deo ovih izmena.

## Organizacija i kreirane datoteke

| Datoteka/modul | Odgovornost |
|---|---|
| `notebooks/05_training_experiments.ipynb` | Instalacija, platforma, putanje, GPU, parametri, podskupovi i koraci A–E |
| `notebooks/06_model_evaluation.ipynb` | Tabele, grafikoni, validacija, FROC, primeri, zaključavanje testa i benchmark |
| `src/wrist_fracture/experiments/environment.py` | Detekcija platforme, kopiranje dataseta i opis hardvera |
| `src/wrist_fracture/experiments/datasets.py` | Ugnježđene patient-level liste, provera putanja i identiteta podataka |
| `src/wrist_fracture/experiments/configuration.py` | Identitet konfiguracije, A–C plan, D1–D5, E i opciona ponavljanja |
| `src/wrist_fracture/experiments/runner.py` | Statusi, checkpoint-i, nastavak, resursi i objedinjeni CSV |
| `src/wrist_fracture/experiments/evaluation.py` | Ultralytics evaluacija, uparivanje lezija, FROC, stratifikacija i benchmark |
| `src/wrist_fracture/visualization/experiments.py` | Krive učenja i prikaz TP/FP/FN |
| `configs/experiments/training.yaml` | Svi zajednički hiperparametri |
| `configs/experiments/search.yaml` | Mreže pretrage, kvote pacijenata i augmentacije |
| `requirements-training.txt` | Fiksirane direktne zavisnosti za Python 3.11/3.12 |
| `tests/test_experiments.py`, `tests/test_training_backend.py` | Sintetički testovi bez treninga |

Postojeći `no_augmentation.yaml` ponovo se koristi; `planned.yaml` je ažuriran. `pyproject.toml` dobija opcioni skup `training`. Preuzeti paket za proveru nalazi se u ignorisanom `experiments/vendor-check/`; nije deo izvornog koda projekta.

## Metodologija

A sadrži tri baseline probe. B dodaje devet proba podskupova. C dodaje šest proba na 960/1280; referentnih 640 preuzima se iz A. D počinje najboljom rezolucijom YOLO11-M iz A+C i sekvencijalno pretražuje optimizer/lr0, lrf/scheduler i weight decay, opciono box. D5 prenosi dobitnu konfiguraciju na S/L. E uparuje najbolju dostupnu konfiguraciju svakog modela sa propisanim augmentacijama. `rect=True` i seed 123/2026 ostaju opcioni.

Batch mora biti zajednički za poređenje; bira se 16 ili 8 pre pokretanja grupe. Nema automatskog OOM pokušaja sa drugim batch-om. Za A–C i sve D kandidate koristi isti batch. E notebook filtrira završene konfiguracije; pri objedinjavanju različitih serija posebno proveri da sve izabrane probe imaju isti batch.

Podskupovi imaju tačne kvote 1.066/2.132/3.198/4.264 pacijenta. Pohlepni redosled približno balansira broj slika i pozitivnih slika. Kvantitativni pregled je u `subset_report.csv`; to nije tvrdnja o savršenoj stratifikaciji po svim demografskim obeležjima. Ako povezani duplikati obuhvataju više pacijenata, izrada se zaustavlja radi pregleda grupnih kvota. Postojeći `assert_no_leakage` proverava podelu. Validacija i test ne menjaju se između podskupova.

Identitet eksperimenta je SHA-256 modela, podskupa, identiteta podataka, svih eksplicitnih trening parametara, verzije Ultralytics-a i politike Albumentations-a. Identitet podataka obuhvata manifest, kontrolne sume slika, sadržaj anotacija, algoritam podskupova i seed njihovog izbora. Putanje platforme nisu naučni parametri. Uz YAML čuvaju se potpisi lista, pa pogrešan dataset ne može da se veže uz isti ID neprimećeno.

## Ultralytics kompatibilnost

Izabrana je verzija **8.3.221**. Parametri za A–E proveravaju se kroz njen `get_cfg` bez instanciranja modela. Njena detection fitness funkcija bira checkpoint prema mAP@50–95. Parametri kao `cutmix` i `multi_scale` postoje u toj verziji. Podrazumevani Albumentations može dodati transformacije i kada su YAML intenziteti nula, zato runner privremeno zamenjuje njegov konstruktor praznom transformacijom. Paket na disku ostaje netaknut; radnici dobijaju prazan objekat. Podržan je jedan GPU i jedan trening po procesu.

Provereni izvori: [konfiguracija verzije 8.3.221](https://github.com/ultralytics/ultralytics/blob/v8.3.221/ultralytics/cfg/default.yaml), [augmentacije](https://github.com/ultralytics/ultralytics/blob/v8.3.221/ultralytics/data/augment.py), [nastavak treninga](https://github.com/ultralytics/ultralytics/blob/v8.3.221/ultralytics/engine/trainer.py).

## Izlaz i nastavak

Svaka proba ima direktorijum `<output_root>/<id>/` sa konfiguracijom, statusom, opisom hardvera i Ultralytics `train/` izlazom. `experiments.csv` se obnavlja iz pojedinačnih zapisa. Statusi su pending/running/completed/failed/interrupted. Završene probe se preskaču i pri ponovljenom pojavljivanju u D/E koracima.

Nastavak zahteva sopstveni pouzdan `last.pt`, optimizer stanje i nezavršenu epohu. Konfiguracija se poredi sa `train_args`. Radna kopija `resume.pt` dobija putanje nove platforme; izvorni checkpoint se ne menja. Nema tihog novog treninga ako je checkpoint oštećen ili nedostaje. Ako prekid nastane pre prvog checkpoint-a, pregledaj i arhiviraj neuspešni direktorijum pre namernog novog pokušaja.

Lock štiti jedan output_root od istovremenih runner-a. Pri nasilnom gašenju status može ostati running i lock opstaje. Proveri da proces više ne radi pa ručno ukloni `.runner.lock`; sledeći poziv koristi last.pt. Ultralytics može završne checkpoint-e očistiti od optimizer stanja; takav checkpoint nije namenjen resume-u.

Za drugu platformu prenesi ceo direktorijum probe sa CSV istorijom i težinama, ponovo generiši lokalne liste iz istog dataseta, pa pozovi runner. Sam objedinjeni CSV nije dovoljan za nastavak. `merge_registries` objedinjuje CSV datoteke, daje prednost završenim zapisima i odbija konfliktne završene rezultate istog ID-a. Ne pišemo istovremeno u zajednički CSV sa više platformi.

Na Colabu rezultate postavi na montirani Drive, dataset kopiraj u novu `/content` putanju. Kopiranje ne prepisuje postojeću kopiju da se verzije ne bi mešale. Na Kaggle-u privatni Dataset dodaj kroz Add Input; `/kaggle/working` postaje trajan tek uz Save Version/izvoz. Repo i autentifikacija podešavaju se kroz platformu; nema ugrađenih privatnih URL-ova ili tokena.

## Metrike i granice tumačenja

Registar sadrži P/R/F1, mAP@50 i mAP@50–95, train/val loss iz najbolje epohe, broj i najbolju epohu, trajanje pokušaja, vreme po epohi iz CSV-a, parametre, GFLOPs i veličinu best.pt. Posle resume-a Ultralytics kumulativno vreme u CSV-u može početi iznova; ukupno `training_seconds` sabira zabeležene pokušaje, a nasilno ugašen pokušaj može ostati nepotpun. Za precizno poređenje vremena koristi neprekinute probe istog hardvera.

RAM je uzorkovani zbir RSS glavnog procesa i radnika, sa intervalom 0,2 s; deljene stranice mogu biti uračunate više puta. GPU metrika je maksimum Torch alocirane memorije, ne ukupna memorija svih procesa prema drajveru. Verzije, CPU/GPU i sistem čuvaju se uz rezultate.

Ultralytics evaluacija čuva PR krive, confusion matrix i JSON. Dodatna analiza koristi normalizovane koordinate i uparivanje po opadajućoj pouzdanosti, jedan TP po anotaciji, IoU≥0,5. FROC daje osetljivost po leziji i FP po svim slikama, ograničen početnim conf=0,001 i max_det=300. Bez lezija osetljivost je NaN. Prag za TP/FP/FN primere bira se na validaciji.

Analiza veličine daje Recall po relativnoj površini anotacije (≤1%, ≤5%, >5%). To nije COCO AP small/medium/large. FP veličina pripada predikciji. AP/LAT analiza zahteva eksplicitnu proverenu mapu metapodataka; podrazumevano je isključena.

Pre testa `freeze_selection` jednom zapisuje finalne konfiguracije i obrazloženje. Test rezultati ostaju van registra za optimizaciju. Ovaj zapis podržava disciplinu eksperimenta; nije sistem kontrole pristupa podacima. Posle testa nema promene pragova ili modela na osnovu test rezultata.

Benchmark koristi iste prethodno učitane slike, rezoluciju, batch=1, FP32, CPU niti, NMS, zagrevanje i broj ponavljanja za sve finaliste u istom procesu. Meri ceo predict poziv bez diska/crtanja, sa CUDA sinhronizacijom. Čuva medijanu, p95, FPS, memoriju i protokol. CPU/GPU Pareto analize su odvojene. Vremena treninga sa različitih računara ne upoređujemo neposredno.

## Pokretanje prvog eksperimenta

1. Otvori notebook 05 u GPU okruženju, kloniraj repo i instaliraj `requirements-training.txt`; restartuj kernel.
2. Podesi PROJECT_ROOT, DATASET_SOURCE, OUTPUT_ROOT i opcionu LOCAL_DATASET. Proveri da su rezultati na trajnoj lokaciji.
3. Proveri GPU i verzije, izaberi zajednički batch i pregledaj prikazanu konfiguraciju.
4. Uključi PREPARE_DATA i PREPARE_SUBSETS. Pregledaj kvote, balans i generisane putanje.
5. Uključi REGISTER_PLAN, ostavi EXECUTE_TRAINING=False i pregledaj pending zapise.
6. Kada želiš stvarno izvršavanje, postavi GROUP='A' i EXECUTE_TRAINING=True. Za jednu probu koristi `runner.run(plan['A'][0], execute=True)`.
7. Posle A–C nastavi sekvencijalno D i E; tek nakon validacionih odluka otvori završni test u notebooku 06.

## Provere implementacije

Standardno: `python -m unittest discover -s tests -v`. Testovi backend-a se preskaču ako Ultralytics nije instaliran. Za ovu implementaciju preuzet je stvarni wheel 8.3.221 i dodat samo na test putanju, bez instaliranja novih Torch paketa u postojeće okruženje. Nijedan model nije učitan i stvarni trening nije pozvan; lifecycle test koristi mock YOLO objekat.

**Rezultat: 53 testa prolaze**, uključujući tri testa sa stvarnim Ultralytics paketom 8.3.221. Provereni su plan A–E, naslednost parametara, deduplikacija, balansirani ugnježđeni prefiksi, pacijentsko curenje, putanje i kopiranje, izmene anotacija/lista, isti identitet na Windows/Linux završecima redova, statusi failed/interrupted/completed, zaključavanje registra, validnost i premeštanje checkpoint-a, spajanje registara, izbor pobednika, FROC sa negativnim slikama i podrazumevano odsustvo AP/LAT pretpostavki. Notebookovi imaju validan nbformat. Sve njihove podrazumevane kodne ćelije izvršene su sa blokiranim YOLO konstruktorom, bez učitavanja YOLO modela i bez treninga. Prošao je i `git diff --check`.

Na stvarnom manifestu potvrđeno je: train 14.229 slika / 4.264 pacijenta, val 3.049 / 914, test 3.049 / 913, bez grupa duplikata koje povezuju više pacijenata. Generisane su i proverene putanje sva četiri stvarna podskupa u ignorisanom `results/phase4-preflight/datasets/`, bez kopiranja slika i bez treninga.

| Podskup | Pacijenti | Slike | Pozitivne slike |
|---|---:|---:|---:|
| D25 | 1.066 | 3.556 | 66,76% |
| D50 | 2.132 | 7.108 | 66,71% |
| D75 | 3.198 | 10.663 | 66,73% |
| D100 | 4.264 | 14.229 | 66,67% |

Preflight datoteke služe proveri implementacije. Za eksperimente generiši nove liste u odabrani OUTPUT_ROOT kroz notebook 05.

Kompletan trening, stvarni GPU resume i performanse na Colabu/Kaggle-u ostaju za prvo autorizovano izvršavanje. Lokalna provera koristi postojeći Python 3.13/Torch 2.15, pa ne predstavlja integracioni test celog preporučenog Python 3.11/3.12 i Torch 2.9 okruženja. Direktne verzije su fiksirane; tranzitivne zavisnosti i CUDA drajver nisu zaključani univerzalnim lockfile-om.
