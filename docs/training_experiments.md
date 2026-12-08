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

Batch mora biti zajednički za poređenje; planirana vrednost je 32 za sve modele i proverava se na Tesla T4 GPU-u. Nema automatskog OOM pokušaja sa drugim batch-om. Za A–C i sve D kandidate koristi isti batch. E notebook filtrira završene konfiguracije; pri objedinjavanju različitih serija posebno proveri da sve izabrane probe imaju isti batch.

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

Na Colabu rezultate postavi na montirani Drive, a lokalni dataset u `/content`.
`prepare_paths` proverava postojeću lokalnu kopiju i ponovo je koristi kada je
kompletna i odgovara izvoru. Nepotpuna ili promenjena kopija priprema se u
privremenom direktorijumu; tek posle uspešne provere zamenjuje odredište, a
prethodno odredište ostaje kao `.backup-*`. Prekid kopiranja ne objavljuje
delimičan dataset i ne menja prethodnu kopiju. Rezervne kopije zauzimaju prostor
dok ih korisnik ne ukloni. Potreban je prostor za novu kopiju i, za ZIP, arhivu.
Koristi jedan proces za pripremu iste lokalne putanje.

Provera poredi kompletan spisak fajlova i sadržaj sa izvorom, kao i prisustvo
svih slika i anotacija iz manifesta. Generisani Ultralytics `*.cache` fajlovi
nisu deo verzije. Dataset, manifest, YAML, slike, anotacije i podela se ne
prepravljaju. Ovo proverava vernost kopije pripremljenom izvoru; nije zamena
za naučnu validaciju izvornog dataseta iz notebooka 04.

Za direktorijum se u susednom `.source-index.json` fajlu keširaju izvorne
SHA-256 sume i veličine/mtime/ctime svakog fajla. Pri ponavljanju se obilazi
izvorni spisak; manifest i YAML uvek se čitaju, ostali izvorni fajlovi ponovo
se čitaju ako su im promenjene metapodatke. Lokalni fajlovi uvek se čitaju i
proveravaju SHA-256 sumama. Izvor se ne sme menjati tokom pripreme.
Ako postoji mogućnost promene izvora uz očuvane veličine i vremenske oznake,
koristi `verify_source=True` (`VERIFY_SOURCE=True` u notebooku) za punu proveru.
Obilazak mnogo Drive fajlova i dalje može biti spor; ZIP uklanja taj trošak.

Za nove Colab sesije pripremi ZIP jednom, izvan dataset direktorijuma:

```python
import shutil
from pathlib import Path

source = Path('/content/drive/MyDrive/fracture-yolo/dataset')
# Pokrenuti jednom po verziji, nikako pri svakom Run all.
shutil.make_archive(str(source.parent / 'dataset-v1'), 'zip', root_dir=source)
```

Zatim u notebooku postavi `DATASET_SOURCE` ili `WRIST_DATASET` na
`/content/drive/MyDrive/fracture-yolo/dataset-v1.zip`, a `LOCAL_DATASET` ostavi
na `/content/wrist-fracture-v1`. ZIP mora imati manifest.csv/data.yaml/images/
labels/ direktno u korenu. ZIP je autoritativni izvor verzije; regeneriši ga
ako promeniš dataset. Ne poredi se automatski sa odvojenim direktorijumom.
Centralni ZIP indeks (veličine i CRC32) čita se pri svakom pozivu; proverava
se sadržaj lokalnih fajlova, pa važeća kopija ne zahteva prenos arhive.
CRC32 proverava slučajnu korupciju, nije kriptografski dokaz autentičnosti.
Pre prenosa se manifest unutar ZIP-a poredi sa njegovim centralnim indeksom.
Neusaglašenost manifesta, nedostajući članovi ili dodatni fajlovi unutar
`images/` i `labels/` prijavljuju se odmah, bez prenosa cele arhive. Prateći
izveštaji van tih direktorijuma dozvoljeni su i proveravaju se kao svi ostali
članovi; ukupan broj ZIP fajlova ne mora biti dvostruki broj redova manifesta.
Za greške se prikazuju izvorna i lokalna putanja, broj očekivanih/pronađenih
fajlova i do deset primera nedostajućih/dodatnih putanja. Odstupanje veličine
navodi obe veličine u bajtovima, a odstupanje sadržaja obe CRC32/SHA-256 sume.
Greške CSV zaglavlja/zapisa zadržavaju kolone, vrednosti i broj zapisa.
`_matches` pri ponovnoj upotrebi ispisuje uzrok odbijanja; neuspeh provere nove
kopije podiže izuzetak sa istim uzrokom i lancem izvornog izuzetka.
Za novu kopiju arhiva se prenosi kao jedan fajl, zatim lokalno raspakuje i
proverava. Neispravne i nebezbedne ZIP putanje se odbijaju. Poruke prikazuju
napredak prenosa/raspakivanja/provere, trajanje prenosa i ukupno vreme.

`PREPARE_DATA=True` sada bezbedno ostaje uključeno i pri Run all; ne pokreće
trening. U novoj Colab sesiji lokalni disk je prazan, pa je novi prenos potreban.
Na Kaggle-u privatni Dataset dodaj kroz Add Input; `/kaggle/working` postaje
trajan tek uz Save Version/izvoz. Repo i autentifikacija podešavaju se kroz
platformu; nema ugrađenih privatnih URL-ova ili tokena.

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

## Novi zajednicki budzet i pokretanje na Colabu

Zajednicka konfiguracija je `epochs=30`, `patience=7`, `batch=32`,
`imgsz=640`, `amp=True`, `workers=2`. Ostali parametri, SGD, learning rate,
seed 42, augmentacije i patient-level podela ostaju nepromenjeni. C zadrzava
postojecu pretragu rezolucija 960/1280. Nema automatskog smanjivanja batch-a
izmedju modela; vrednost 32 tek treba proveriti na Tesla T4.

Repozitorijum trenutno generise 18 A-C proba (3 + 9 + 6), uz dodatne D/E
kandidate, a ne fiksnu listu od 17. Novi budzet vazi za sve generisane probe;
metodologija i broj kandidata nisu menjani radi dostizanja broja 17.

ID ukljucuje ceo `train` recnik, pa promene epochs/patience/batch daju nove
ID-jeve bez prepisivanja starih direktorijuma. E filtrira i epochs/patience/batch
pre izbora kandidata. Stare konfiguracije i checkpoint-e ne prepravljati.

Za prvi eksperiment od pocetka, bez prethodnog checkpoint-a:

1. Na GitHub postavi ovu verziju projekta. U Colabu izaberi Tesla T4 i restartuj
   sesiju ako je prethodna verzija modula vec uvezena. Koristi nov klon ili
   prethodno azuriraj postojeci klon; setup namerno ne radi automatski git pull.
2. Pokreni sekciju 1 notebooka 05 redom: Drive, repozitorijum i zavisnosti.
   Posle promene biblioteka restartuj sesiju i ponovi sekciju 1.
3. Pre sekcije 2 postavi nov, prazan direktorijum rezultata na Drive-u:
   `os.environ['WRIST_RESULTS'] = '/content/drive/MyDrive/fracture-yolo/results/e30-p7-b32-from-scratch-01'`.
   Proveri da direktorijum ne postoji. Za novi pokusaj koristi novo ime;
   stare rezultate ne brisi i ne kopiraj njihove checkpoint-e u novu putanju.
4. U sekciji 2 proveri `DATASET_SOURCE` (pripremljeni dataset sa Drive-a).
   Ostavi `PREPARE_DATA=True`, izvor na Drive-u i lokalnu putanju
   `/content/wrist-fracture-v1`; postojeća kopija se proverava i ponovo koristi.
   `OUTPUT_ROOT` mora ostati unutar montiranog `/content/drive/MyDrive`.
5. Pokreni sekciju 3 i proveri prikazane vrednosti 30/7/32 i GPU. U sekciji 4
   postavi `PREPARE_SUBSETS=True` i generisi liste i dataset identitet.
6. U sekciji 5 postavi `REGISTER_PLAN=True`, a `EXECUTE_TRAINING=False`, pa
   registruj novi plan. D/E prekidace ostavi iskljucene.
7. Za pokretanje samo prvog eksperimenta izvrsi zasebnu celiju:

   ```python
   first = plan['A'][0]  # YOLO11-S, D100, 640; pocinje od yolo11s.pt COCO tezina
   assert not (OUTPUT_ROOT / first['id'] / 'train').exists()
   runner.run(first, execute=True, device=DEVICE)
   ```

Ovaj poslednji poziv je uputstvo za korisnika; nije izvrsen tokom izmene projekta.
Checkpoint-i `train/weights/last.pt`, `best.pt`, metrike `train/results.csv`,
konfiguracija i registar nastaju direktno ispod Drive `OUTPUT_ROOT/<id>/`.
Ponovni poziv istog `runner.run` posle prekida nastavlja validan `last.pt` sa
optimizer stanjem i epohom; za potpuno nov pocetak ponovi postupak sa novim
praznim output direktorijumom. Posle nasilnog prekida ukloni `.runner.lock`
samo nakon provere da prethodni proces vise ne radi. Prekid pre prvog
checkpoint-a nema stanje za nastavak. Zavrsetak ili early stopping nije prekid
za resume; takvi checkpoint-i mogu biti bez optimizer stanja.
