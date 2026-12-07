# **Faza 4 — Planiranje eksperimenata i treniranje modela**

## **1. Cilj istraživanja**

Cilj je analizirati ponašanje YOLO11-S, YOLO11-M i YOLO11-L modela za detekciju preloma ručnog zgloba kod dece u zavisnosti od:

- Veličine i kapaciteta modela.
- Količine trening podataka.
- Ulazne rezolucije.
- Izbora hiperparametara.
- Primene augmentacije.

Fokus nije isključivo na pronalaženju najboljeg modela, već na razumevanju njegovog ponašanja i kompromisa između kvaliteta detekcije i računske efikasnosti.

## **2. Eksperimentalno okruženje**

- Treniranje na Google Colabu ili drugom računaru sa odgovarajućim GPU-om.
- Projekat mora biti nezavisan od okruženja u kojem se izvršava.
- Nastavljamo sa modularnom arhitekturom.
- Konfiguracije eksperimenata čuvamo u YAML datotekama.
- Automatski čuvamo težine modela, konfiguracije, metrike, grafikone i vreme izvršavanja.
- Sve uporedne testove računske efikasnosti izvršavamo na istoj mašini, pod jednakim uslovima.

## **3. Organizacija notebookova**

| Notebook                        | Namena                                          |
| ------------------------------- | ----------------------------------------------- |
| `05_training_experiments.ipynb` | Treniranje modela i izvršavanje eksperimenata   |
| `06_model_evaluation.ipynb`     | Evaluacija, vizuelizacija i poređenje rezultata |

Implementaciona logika ostaje u `src/wrist_fracture/`, dok notebookovi služe za izvršavanje, analizu i dokumentovanje eksperimenata.

## **4. Zajednički uslovi treniranja**

| Parametar            | Odluka                                     |
| -------------------- | ------------------------------------------ |
| Modeli               | YOLO11-S, YOLO11-M, YOLO11-L               |
| Broj klasa           | 1 — `fracture`                             |
| Početne težine       | COCO pretrained — transfer learning        |
| Podela podataka      | 70/15/15, patient-level                    |
| Seed                 | 42                                         |
| Početna rezolucija   | 640 × 640                                  |
| Početna augmentacija | Isključena                                 |
| Early stopping       | Da                                         |
| Batch size           | Isti za sva tri modela, ako GPU dozvoljava |
| Probni trening       | Nije planiran                              |

Validacioni skup koristimo za izbor hiperparametara i konfiguracija, dok test skup ostavljamo za završnu evaluaciju.

## **5. Plan eksperimenata**

### **Eksperiment A — Baseline**

Treniranje sva tri modela na 100% trening podataka, pod jednakim početnim uslovima.

### **Eksperiment B — Uticaj količine podataka**

Ispitivanje uticaja količine trening podataka na performanse različitih veličina modela.

| Model    | D25 | D50 | D75 | D100 |
| -------- | --- | --- | --- | ---- |
| YOLO11-S | S25 | S50 | S75 | S100 |
| YOLO11-M | M25 | M50 | M75 | M100 |
| YOLO11-L | L25 | L50 | L75 | L100 |

#### **Predložena struktura trening podskupova**

D100

100%

D75

75%

D50

50%

D25

25%

\\(D\_{25}\subset D\_{50}\subset D\_{75}\subset D\_{100}\\)

Podskupovi se formiraju na nivou pacijenata i međusobno su ugnježđeni. Validacioni i test skup ostaju nepromenjeni.

Eksperimenti A i B zajedno obuhvataju **12 treninga**.

### **Eksperiment C — Uticaj rezolucije**

Ispitivanje uticaja povećanja ulazne rezolucije na kvalitet detekcije, posebno kod manjih preloma, kao i na računarsku efikasnost.

### **Eksperiment D — Optimizacija hiperparametara**

Definisanje i obrazlaganje pojedinačnih hiperparametara, njihovih mogućih vrednosti i ispitivanje uticaja na performanse modela.

Metoda pretrage optimalnih hiperparametara još nije izabrana.

### **Eksperiment E — Uticaj augmentacije**

Primena augmentacija prilagođenih rendgenskim snimcima na sva tri modela, koristeći najbolje prethodno pronađene konfiguracije.

Poređenje rezultata sa i bez augmentacije.

## **6. Evaluacija modela**

### **Metrike kvaliteta detekcije**

| Metrika               | Namena                                                                      |
| --------------------- | --------------------------------------------------------------------------- |
| Precision             | Pouzdanost pozitivnih detekcija                                             |
| Recall                | Uspešnost pronalaženja stvarnih preloma                                     |
| F1-score              | Balans precision i recall metrike                                           |
| mAP\@50               | Kvalitet detekcije pri IoU pragu 0,50                                       |
| mAP\@50–95            | Kvalitet detekcije pri različitim IoU pragovima                             |
| Train/validation loss | Praćenje procesa učenja                                                     |
| FROC — predlog        | Osetljivost detekcije u odnosu na broj lažno pozitivnih detekcija po snimku |

Dodatno ćemo razmotriti analizu uspešnosti detekcije u zavisnosti od veličine bounding box-eva.

### **Računarska efikasnost**

Pratimo broj parametara, FLOPs, veličinu modela, vreme treniranja i vreme inferencije na CPU i GPU.

### **Vizuelna analiza**

U evaluacionom notebooku prikazujemo PR krive, confusion matrix, krive učenja, uspešne detekcije, propuštene prelome, lažno pozitivne detekcije i poređenje ponašanja modela na istim snimcima.

### **Konačno poređenje**

Koristimo **Pareto analizu** za ispitivanje kompromisa između kvaliteta detekcije i računarske efikasnosti.

## **7. Otvorena pitanja za diskusiju**

Čuvanje i prenos dataseta

Priprema prenosivog eksperimentalnog okruženja

Formiranje trening podskupova

Broj epoha

Early stopping i patience

Batch size

Optimizer

Learning rate

Weight decay

Ostali hiperparametri

Grid Search ili alternativna metoda optimizacije

Izbor dodatnih rezolucija

Ponavljanje eksperimenata sa različitim seed vrednostima

Izbor konkretnih augmentacija

Kriterijumi izbora optimalne konfiguracije

Metodologija završne evaluacije

Redosled eksperimenata i procenti trening podskupova za sada predstavljaju radni plan, koji možemo dodatno prilagoditi tokom diskusije.

Kada razjasnimo sve otvorene stavke, sastavićemo prompt za Codex za implementaciju eksperimentalnog okruženja i infrastrukture za treniranje. Tek nakon toga prelazimo na izvršavanje eksperimenata.
