# Priprema podataka i predobrada

Faza 3 se izvršava kroz [04_data_preparation.ipynb](../notebooks/04_data_preparation.ipynb).
Funkcije su u `src/wrist_fracture/data/preparation.py`, a poređenje slika i prikaz
konačnih oznaka u `src/wrist_fracture/visualization/preparation.py`.
Izvori i njihove veze ponovo se proveravaju, bez ponavljanja EDA analiza.

## Anotacije i obuhvat

Sve fizičke slike se zadržavaju. Izvorna klasa `fracture` mapira se na 0, a ostale
klase se izostavljaju iz izvedenih TXT datoteka. Koordinate ostaju normalizovane
`cx cy width height`; geometrija se ne skalira jer nema resize-a. Identični
okviri iste slike se uklanjaju deterministički, dok se različiti preklapajući
okviri zadržavaju. Proveravaju se konačne vrednosti, pozitivna veličina, raspon
i ivice. Samo izvozno zaokruživanje do 1e-6 može da se koriguje uz zapis u izveštaju.
Nevalidni okviri su evidentirani i izdvojeni iz očišćenih oznaka. Nerešene greške
parsera blokiraju izvoz, umesto da pogrešno proglase sliku negativnom.

Svaka slika dobija TXT, uključujući prazan TXT kada nema anotiranog preloma.
To je anotacioni status, ne potvrđena klinička negativnost. Prazne anotacije,
nepoznati izvori i nedostajuće datoteke nisu međusobno zamenljivi.

## Podela i leakage

Seed je 42. Cilj 70/15/15 odnosi se na približne udele slika i pacijenata.
Pacijenti se ne dele između skupova. Algoritam sa osam determinističkih početnih
rasporeda i 8.000 predloga lokalnih zamena po rasporedu minimizuje relativna
kvadratna odstupanja broja svih, pozitivnih i negativnih slika i pacijenata.
Kvota pacijenata određuje se metodom najvećeg ostatka. Povezani duplikati imaju
prednost nad tačnim ostvarivanjem kvota. Kod nedeljivih grupa ciljni udeli nisu
garantovano tačno ostvarivi; notebook prikazuje stvarne brojeve i odstupanja.

Balansiranje znači približno očuvanje prevalencije anotiranog preloma u sva tri
skupa. Nema poduzorkovanja, dupliciranja slika radi balansiranja ili cilja 50/50.
Svi pregledi istog pacijenta ostaju zajedno. Kandidati za identične izvorne ZIP
datoteke izdvajaju se preko CRC/veličine i potvrđuju SHA-256 otiskom, a povezani
pacijenti zajedno se raspoređuju. CRC sam nije dokaz identičnosti.

Po izvozu se za sve slike proveravaju i otisci originalnih dekodiranih i
konvertovanih rastera. Identični rasteri između skupova blokiraju objavljivanje
`data.yaml`; ako se takav slučaj pojavi, potrebna je revizija grupa i novi izvoz,
bez uklanjanja slika. Ovo ne otkriva sve približne duplikate, drugačija kadriranja
ili pogrešno dodeljene identitete u izvornim metapodacima.

Manifest zamrzava podelu za kasnije eksperimente. Val/test se ne preraspodeljuju
prilikom poređenja modela i količine trening podataka. Ne učimo parametre
konverzije ili modela iz test skupa.

## Intenziteti

Koristi se fiksna linearna kvantizacija celog teorijskog unsigned 16-bitnog raspona:

```python
uint8 = ((uint16.astype(np.uint32) + 128) // 257).astype(np.uint8)
```

Mapiranje je monotono i jednako za sve slike, bez odsecanja percentila, prilagođavanja
kontrasta po slici ili učenja globalnih granica. EDA pokazuje širok raspon intenziteta,
pa je ovo konzervativna početna konverzija koja ne uvodi dodatno klipovanje.
Krajevi 0 i 65535 prelaze u 0 i 255. Greška rekonstrukcije `uint8 * 257` je najviše
128 DN, oko 0,195% punog raspona. Originali ostaju sačuvani za proveru i kasnija
istraživanja. Gubitak tonske preciznosti je neizbežan; numerička granica ne garantuje
očuvanje svih dijagnostičkih detalja. Notebook prikazuje uparene snimke sa istim
punim opsegom sivih tonova, bez prikrivanja razlika automatskim P1–P99 prikazom.

Slike ostaju jednokanalni PNG na originalnim dimenzijama. Nema dodatnih filtera,
resize-a, standardizacije, normalizacije ulaza niti augmentacija. PNG kompresija
je bez gubitaka nad već kvantizovanim 8-bitnim rasterom. Ultralytics-u se kasnije
prepuštaju obrada ulazne veličine (`imgsz=640`) i normalizacija tokom treninga.

## Datoteke, validacija i ponovno izvršavanje

```text
data/processed/grazpedwri-dx-fracture/
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
  data.yaml
  manifest.csv
  preparation.json
  validation.json
  .checkpoints/*.json
```

`preparation.json` identifikuje izvorne SHA-256 otiske, inventar, očišćene oznake,
podelu, seed, algoritam i verzije relevantnih biblioteka. `manifest.csv` sadrži
vezu slike, pacijenta, skupa i izvora, dimenzije, broj okvira i izlazne otiske.
`results/data_preparation/` sadrži tabelu nepravilnosti, statistiku, izbor galerija
i završni izveštaj sa SHA-256 proverom nepromenjenosti svih šest originalnih fajlova.
Oba direktorijuma su izuzeta iz Git-a postojećim pravilima.

Svaka slika, oznaka i kontrolni zapis objavljuju se atomskim preimenovanjem.
Konverzija koristi četiri radne niti, svaku sa sopstvenim ZIP čitačem, uz ograničenu
seriju od 32 zadatka. Redosled manifesta i izlazni pikseli ne zavise od broja niti.
Ponovno izvršavanje proverava recept, otisak izlaznog PNG-a i očekivani sadržaj
oznake pre preskakanja slike. Nedostajući ili oštećeni izlazi se ponovo generišu.
Promenjeni recept ne prepisuje postojeći dataset; izaberite novo odredište.
Tuđ sadržaj u odredištu se odbija. Ekskluzivni `.preparation.lock` sprečava
istovremene izvoze. Posle nasilnog gašenja procesa uklonite zastareli lock tek
kada proverite da obrada više nije aktivna. Nedovršene `.part` datoteke se
bezbedno ponovo pišu; validni kontrolni zapisi ostaju upotrebljivi.

Konačna validacija otvara sve PNG/TXT datoteke, proverava format, dimenzije,
otiske, uparivanje, tačan skup datoteka, geometriju, klasu, duplikate i broj
okvira. Dodatne datoteke u `images/` ili `labels/` nisu dozvoljene. Izvoz ne
objavljuje `data.yaml` dok ove provere ne prođu. Apsolutni `path` u YAML-u
omogućava pouzdano lokalno razrešavanje; pri preseljenju celog dataseta treba
promeniti samo taj korenski put.

Za nastavak izvršite notebook ili `scripts/execute_preparation_notebook.py`.
Pun zapis notebook-a se čuva i ako izvršavanje prijavi grešku. Testovi:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Za budući trening postoji `configs/experiments/no_augmentation.yaml` sa
eksplicitno isključenim augmentacijama. To su argumenti koje budući runner
mora da prosledi Ultralytics-u; sam fajl ne pokreće trening i ne menja
podrazumevana podešavanja biblioteke automatski. Augmentacije ostaju za poslednji
eksperiment. Verziju Ultralytics-a i njegove prihvaćene argumente treba fiksirati
pri implementaciji treninga, zajedno sa PyTorch/CUDA okruženjem.

Format dataseta prati [zvaničnu YOLO dokumentaciju](https://docs.ultralytics.com/datasets/detect/).
`imgsz` i opcije augmentacije opisani su u
[zvaničnom uputstvu za trening](https://docs.ultralytics.com/modes/train/).

## Rezultati izvršavanja

Izvršavanje nad postojećim GRAZPEDWRI-DX izvorima zadržalo je svih 20.327 slika
i 18.090 okvira preloma. Od ukupno 47.443 izvorna objekta, 29.353 objekta drugih
klasa izostavljeno je iz izvedenih oznaka. Nisu pronađeni duplirani ili nevalidni
okviri; izveštaj nepravilnosti zato ima zaglavlje bez redova.

| Skup | Slike | Pacijenti | Sa anotiranim prelomom | Bez anotiranog preloma | Okviri |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 14.229 | 4.264 | 9.486 | 4.743 | 12.686 |
| val | 3.049 | 914 | 2.032 | 1.017 | 2.716 |
| test | 3.049 | 913 | 2.032 | 1.017 | 2.688 |

Ostvareni udeli slika su 70,0005% / 14,9998% / 14,9998%. Udeo slika sa
anotiranim prelomom iznosi 66,67% u trening i 66,64% u val/test skupu.
Nema zajedničkih pacijenata niti identičnih rastera između skupova. Sve PNG/TXT
datoteke prošle su validaciju, a SHA-256 otisci svih šest izvornih datoteka
ostali su isti. Maksimalna greška kvantizacije je 128 DN. Prosek srednjih
apsolutnih grešaka po slici je oko 59,41 DN; to nije prosek ponderisan brojem
piksela celog skupa.

Notebook je izvršen iz čistog kernela i sačuvan sa svim rezultatima, bez grešaka
ili upozorenja u izlazima ćelija. Svih 38 testova prolazi. Kontrolni izveštaj je
u `results/data_preparation/preparation_report.json`, a lokalna YOLO konfiguracija
u `data/processed/grazpedwri-dx-fracture/data.yaml`.
