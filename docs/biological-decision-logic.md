# Logica biologica a analizei ScalpScan

Document pentru discutie cu un profesor universitar de biologie.

## 1. Ce incercam sa estimam

ScalpScan nu pune diagnostic si nu propune tratamente medicale. Sistemul incearca sa descrie, din imagini ale scalpului, cat de prezente sunt cateva semne vizibile care au relevanta biologica si cosmetica.

Pentru fiecare imagine, sistemul estimeaza sase axe ale starii scalpului:

1. **Micro-flaking** - descuamare fina, particule mici de keratina desprinse de pe suprafata scalpului.
2. **Excess sebum** - aspect gras/lucios, compatibil cu sebum crescut la nivelul scalpului.
3. **Interfollicular erythema** - roseata intre foliculi, semn vizual de iritatie sau inflamatie cutanata.
4. **Follicular pustules** - leziuni/puncte inflamatorii la nivel folicular, compatibile vizual cu reactie inflamatorie locala.
5. **Dandruff** - scuame vizibile mai mari, asociate cu matreata/descuamare mai evidenta.
6. **Hair loss** - rarire vizibila, scaderea acoperirii cu fire de par sau aspect de densitate redusa.

Fiecare axa primeste un scor ordinal:

- `0` = normal / semn absent sau nesemnificativ
- `1` = usor
- `2` = moderat
- `3` = sever

Important: scorurile sunt **categorii de severitate**, nu masuratori clinice absolute. De exemplu, sistemul nu masoara direct densitatea foliculara pe cm2, diametrul firului de par in micrometri sau procentul exact al suprafetei acoperite de scuame.

## 2. Ce informatii sunt preluate din imagini

Din imagini extragem doua tipuri de informatie.

### A. Semne biologice vizibile

Modelul invata asocierea dintre aspectul imaginii si etichetele biologice din dataset. Practic, el transforma imaginea in scoruri pentru cele sase semne de mai sus.

Interpretarea biologica este:

- **Scuame fine si matreata**: semnale despre turnover-ul stratului cornos si desprinderea keratinocitelor. Daca scorul este mare, profilul este orientat spre produse anti-matreata sau de curatare a scalpului.
- **Sebum crescut**: semnal despre activitatea glandelor sebacee si acumularea de lipide la suprafata scalpului. Daca scorul este mare, profilul este orientat spre produse pentru scalp gras, curatare si control al sebumului.
- **Eritem interfolicular**: semnal vizual de reactivitate cutanata. Nu il numim diagnostic, dar il tratam ca indicator de sensibilitate/iritatie si evitam recomandari agresive.
- **Pustule foliculare**: semnal inflamator localizat la nivelul foliculilor. Este tratat ca motiv de prudenta si poate declansa mesaj de consult dermatologic.
- **Cadere/rarire vizibila**: semnal de scadere a densitatii aparente sau acoperirii scalpului. Nu deducem cauza caderii din imagine, ci doar severitatea vizibila a raririi.

### B. Calitatea imaginii

Inainte ca scorurile sa fie considerate solide, sistemul estimeaza calitatea imaginii prin trei indicatori simpli:

- **Luminozitate**: daca imaginea este prea intunecata sau prea arsa, semnele cutanate devin greu de citit.
- **Contrast**: daca diferenta dintre piele, fire de par si scuame este slaba, separarea vizuala este mai nesigura.
- **Claritate**: daca imaginea este miscata sau nefocusata, detaliile fine precum scuamele mici sau pustulele pot fi ratate.

Acestea sunt combinate intr-un scor de calitate intre `0` si `1`. Sub aproximativ `0.45`, imaginea este considerata slaba si sistemul recomanda recapturare sau interpretare cu prudenta.

## 3. Cum interpretam mai multe imagini

Scalpul nu este uniform. O problema poate fi localizata in vertex, frontal, lateral sau occipital. De aceea sistemul accepta mai multe view-uri:

- `TH` = top
- `LH` = stanga
- `RH` = dreapta
- `BH` = spate

Cand exista mai multe imagini, scorurile sunt combinate astfel:

- imaginile cu incredere mai mare contribuie mai mult;
- imaginile cu incredere foarte mica sunt folosite mai putin sau excluse din fuziune;
- pentru semne localizate biologic, cum sunt eritemul, pustulele si rarirea parului, un semn sever vazut clar intr-o singura zona nu este diluat excesiv de imagini normale din alte zone.

Aceasta alegere este importanta biologic: o inflamatie foliculara sau o zona de rarire poate fi reala chiar daca nu apare pe tot scalpul.

## 4. Ce metadate clinice pot influenta analiza

Pe langa imagini, versiunea clinica a sistemului poate primi context suplimentar:

- grupa de varsta;
- sexul biologic raportat;
- afectiuni cunoscute;
- produse folosite curent;
- tratamente sau interventii recente;
- istoric de scalp sensibil/iritabil;
- prurit;
- durere;
- crestere recenta a caderii parului;
- servicii chimice recente, de exemplu vopsire/decolorare;
- scanari anterioare si evolutia scorurilor in timp.

Aceste date nu inlocuiesc imaginea. Ele ajuta la prudenta interpretarii. De exemplu, eritemul dupa servicii chimice recente este tratat mai atent decat o roseata minima fara simptome.

## 5. Ce deductii facem in prezent

Deductiile actuale sunt prudente si limitate la observabil.

Putem spune:

- exista un nivel vizibil de descuamare fina, sebum, eritem, pustule, matreata sau rarire;
- unul dintre aceste semne este dominant in setul de imagini;
- exista un scor compus de **flaking**, calculat din micro-flaking si dandruff;
- exista un scor compus de **oiliness**, dat de excess sebum;
- exista un scor compus de **inflammation**, dat de maximul dintre eritem si pustule;
- exista un scor de **hair-loss burden**, dat de axa hair loss;
- analiza are incredere mare sau scazuta, in functie de imagine si de certitudinea modelului.

Nu deducem:

- cauza biologica exacta a caderii parului;
- tipul de alopecie;
- infectie bacteriana/fungica;
- dermatita seboreica, psoriazis, foliculita sau alta boala ca diagnostic;
- necesitatea unui medicament;
- tratament personalizat medical.

Aceasta separare este intentionata. Sistemul este un instrument de screening, orientare cosmetica si monitorizare, nu un act medical.

## 6. Cum se decide recomandarea de produse

Dupa analiza, profilul scalpului este folosit pentru a ordona produse din catalog. Catalogul contine produse cu metadate precum:

- tip de scalp tinta;
- probleme/concerns declarate de produs;
- efecte promise;
- ingrediente active mentionate;
- pret;
- disponibilitate;
- link si imagine produs.

Sistemul nu alege produsul dupa brand, ci dupa potrivirea dintre profilul biologic si etichetele produsului.

### Reguli principale

- Daca scorurile de **micro-flaking** sau **dandruff** sunt crescute, cautam produse marcate pentru matreata, descuamare sau scalp uscat.
- Daca scorul de **excess sebum** este crescut, cautam produse pentru scalp gras, oil-control sau curatare mai profunda.
- Daca scorul de **interfollicular erythema** este crescut, cautam produse pentru scalp sensibil/pruriginos si evitam logica de curatare agresiva ca mesaj principal.
- Daca exista **follicular pustules**, sistemul devine mai prudent si poate recomanda consult dermatologic, nu doar produs cosmetic.
- Daca scorul de **hair loss** este crescut, cautam produse marcate pentru caderea parului sau stimularea/fortifierea parului, dar fara a promite tratarea cauzei.

### Ingrediente folosite ca indicii secundare

Pe langa etichetele produsului, unele ingrediente sau claims pot adauga un mic avantaj in ranking:

- pentru sensibilitate/eritem: indicii precum ghimbir sau stejar, cand apar in descriere;
- pentru rarire/cadere: indicii precum ghimbir sau cafeina.

Aceste ingrediente nu sunt tratate ca dovada clinica de eficacitate. Ele sunt doar semnale comerciale/cosmetice care pot ajuta la departajarea produselor cand profilul scalpului este compatibil.

### Alti factori

- Daca utilizatorul da un pret maxim, produsele peste acel pret sunt penalizate.
- Produsele disponibile in stoc primesc un mic avantaj.
- Daca un produs nu se potriveste clar cu niciun semn, poate ramane ca recomandare generala, dar cu scor mai mic.

## 7. Cand sistemul recomanda prudenta sau consult

Sistemul ridica avertizari cand:

- imaginea are calitate slaba;
- increderea modelului este scazuta;
- eritemul interfolicular este sever;
- pustulele foliculare sunt moderate sau severe;
- rarirea/caderea vizibila este severa;
- utilizatorul raporteaza durere sau context recent relevant, cum ar fi servicii chimice.

In aceste cazuri, mesajul corect este de tipul: "merita evaluare dermatologica" sau "interpretarea trebuie facuta cu prudenta", nu "aveti boala X".

## 8. De ce aceasta logica are sens biologic

Scalpul este un ecosistem cutanat cu mai multe componente observabile:

- strat cornos si descuamare;
- productie sebacee;
- status inflamator al pielii;
- integritatea si densitatea unitatilor pilosebacee;
- distributia spatiala a semnelor pe regiuni ale scalpului.

Modelul nu intelege biologia in sens cauzal, dar poate invata tipare vizuale corelate cu aceste componente. De aceea rezultatul trebuie citit ca o harta de semne vizibile:

- "ce se vede";
- "cat de sever pare";
- "cat de sigura este observatia";
- "ce tip de produs cosmetic se potriveste cel mai bine";
- "cand este mai corect sa trimitem catre specialist".

## 9. Rezumat scurt

Pipeline-ul actual este:

1. Primim una sau mai multe imagini ale scalpului.
2. Verificam calitatea imaginii: luminozitate, contrast, claritate.
3. Estimam sase scoruri biologice vizibile, fiecare de la `0` la `3`.
4. Combinam mai multe view-uri fara a pierde semnele localizate.
5. Derivam scoruri compuse: flaking, oiliness, inflammation, hair-loss burden.
6. Daca exista semne severe sau calitate slaba, ridicam avertizari.
7. Potrivim profilul scalpului cu produse din catalog pe baza de concerns, tipuri de scalp, ingrediente si disponibilitate.
8. Returnam recomandari cosmetice si mesaje prudente, fara diagnostic sau prescriptie.

