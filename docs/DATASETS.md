# Датасеты проекта

Сводка наборов, которые используются в измерительном контуре и в подготовке
данных. Сырые данные лежат в `data/raw/` и в git не коммитятся: у публичных
наборов лицензии некоммерческие, у части — не указаны. Числа ниже взяты из
манифестов `data/manifests/logos/*.json` и `data/raw/*/manifest.json`; где
число зависит от прогона, это указано отдельно.

## 1. Публичные бенчмарки: логотипы

| Набор | Роль в проекте | Бренды / классы | Кадры | Объекты | Сплит | Лицензия | Источник | Локально |
|---|---|---|---|---|---|---|---|---|
| **QMUL-OpenLogo** (`QMUL-P`) | Основной протокол: обучение детектора, оценка, контроль постановки | 47 базовых брендов, 62 варианта написания | 27 083 всего; 26 483 train (включая 200 dev); 600 eval | 1 190 eval; 382 dev | Выборка сидом 7; эталоны только из train; dev не пересекается с eval | Только некоммерческое исследование | Su, Zhu, Gong. *Open Logo Detection Challenge*. BMVC 2018; [qmul-openlogo.github.io](https://qmul-openlogo.github.io/) | `data/raw/qmul_openlogo`; `data/manifests/logos/qmul_p.json` |
| **FlickrLogos-47** | Внешняя проверка на новых изображениях знакомых брендов | 47 | 1 402 test; 833 train | 3 705 test; 1 811 train (difficult=1 исключены) | Официальный train/test | Условия набора; проверить перед публикацией артефактов | FlickrLogos-32, Romberg et al., ICMR 2011; вариант 47 классов; [страница набора](https://www.cvl.iis.u-tokyo.ac.jp/projects/logo_classification/) | `data/raw/flickrlogos_32/FlickrLogos_47`; `data/manifests/logos/flickr47.json` |
| **LogoDet-3K** | Перенос на новые бренды; внешний набор | 3 000 доступно; 48 выбрано (seed 7) | 1 114 train; 1 000 test (`test_limit`) | 1 377 test по манифесту; 1 248 после фильтрации в прогоне | Официального сплита нет; `md5(relative_path)[0] % 2 == 1 -> test` | Не указана; ни данные, ни веса в поставку не идут | Wang et al. *LogoDet-3K: A Large-Scale Image Dataset for Logo Detection*. ACM TOMM 2022; [arXiv:2008.05359](https://arxiv.org/abs/2008.05359); [GitHub](https://github.com/Wangjing1551/LogoDet-3K-Dataset) | `data/raw/logodet_3k/LogoDet-3K`; `data/manifests/logos/logodet3k.json` |
| **OSLD** | Галерея unseen-классов для L11 (`draft`); запросы и оценка — на `QMUL-P` | 12 140 классов; 20 849 канонических логотипов; 500 брендов в тесте | 20 023 товарных фото: 15 747 train, 1 843 val, 2 433 test | 25 955 объектов; test — 3 905; часть bbox без метки (`__unknown__`) | Официальный train/val/test; test ∩ train = 0 брендов | CC BY-NC 4.0; только некоммерческое исследование | Bastan et al. *Large Scale Open-Set Deep Logo Detection*. [arXiv:1911.07440](https://arxiv.org/abs/1911.07440); [GitHub](https://github.com/mubastan/osld) | `data/raw/osld`; `data/manifests/logos/osld.json` |
| **LITW** (`litw_cleaned`) | Внешний набор с открытым словарём; пока не в прогонах | 788 брендов | 8 883 кадра; 8 503 с XML, 380 без XML | 25 587 объектов; 25 587 кропов `brandROIs` | 50/50 по `md5(path)`, seed 7: 4 351 train / 4 532 test; 12 400 / 13 187 объектов; 252 бренда только в test | CC BY-SA 4.0 для аннотаций/датасета; изображения — собственность правообладателей | Tüzkö et al. *Open Set Logo Detection and Retrieval*. VISAPP 2018; [arXiv:1710.10891](https://arxiv.org/abs/1710.10891); [Zenodo 5101018](https://zenodo.org/record/5101018); очистка — [ilmonteux/logohunter](https://github.com/ilmonteux/logohunter) | `data/raw/litw_cleaned`; `data/manifests/logos/litw_cleaned.json` |

## 2. Собственные наборы: логотипы

| Набор | Роль в проекте | Масштаб | Сплит | Лицензия | Источник | Локально | Африканских брендов |
|---|---|---|---|---|---|---|---|
| **`za_logos`** | Банк южноафриканских логотипов для `za_synth` и L12 | 133 бренда, 133 логотипа, ширина 500 px | Не применимо (банк логотипов) | Каждый файл под своей лицензией Commons; товарные знаки принадлежат владельцам; только некоммерческое исследование | [Wikimedia Commons: Logos of companies of South Africa](https://commons.wikimedia.org/wiki/Category:Logos_of_companies_of_South_Africa) | `data/raw/za_logos`; `data/raw/za_logos/manifest.json` | **133** |
| **`za_synth`** | Синтетическая проверка южноафриканских брендов; L12 в статусе `draft` | 130 брендов в оценке (131 доступен); 1 048 кадров; 60 негативов; 834 фона | train 282 / dev 249 / test 517; кадр целиком в одном сплите | Логотипы — под своими лицензиями Commons; фоны — MIT / Google Street View; только некоммерческое исследование | Собственный генератор `logo_service.synth.generator.compose`; логотипы — Wikimedia Commons; фоны — [charlottev/google-streetview-images-by-country](https://huggingface.co/datasets/charlottev/google-streetview-images-by-country) | `data/raw/za_synth`; `data/manifests/logos/za_synth.json` | **130** |
| **`african_brands_dataset`** | Целевой набор африканских брендов; **ещё собирается** | 42 бренда; 397 строк метаданных; 410 файлов | Пока нет: датасет в сборке | Public Domain, CC0, CC BY, CC BY-SA; NC/ND исключены; товарные знаки принадлежат владельцам | Собственный сбор: Wikimedia Commons API + Openverse API; см. `README.txt` | `data/raw/african_brands_dataset` | **42** |

### Как получены и сколько занимают

- **QMUL-OpenLogo** — официальный архив; **FlickrLogos-47** — официальный
  архив FlickrLogos-32/47; **LogoDet-3K** — Kaggle-зеркало `lyly99/logodet3k`
  (GitHub авторов файлы напрямую не отдаёт); **OSLD** — `osld.zip` с
  официального GitHub; **LITW** — `litw_cleaned.tar.gz` из
  `ilmonteux/logohunter` (данные — Zenodo 5101018).
- **`za_logos`** — `scripts/research/harvest_za_logos.py`; **`za_synth`** —
  `scripts/research/build_za_synth.py`; **`african_brands_dataset`** — собственный
  сбор из Wikimedia Commons API и Openverse API.
- Текущие размеры на диске: QMUL — 4,35 ГБ; Flickr — 8,97 ГБ; LogoDet-3K —
  3,05 ГБ; OSLD — 0,97 ГБ; LITW — 2,07 ГБ; `za_logos` — около 0,02 ГБ;
  `za_synth` — 0,25 ГБ; `african_brands_dataset` — 0,23 ГБ.

### Негативы для FPR

- `data/negatives_fpr/picsum` — 495 кадров после ручной проверки; используются
  для LogoDet-3K и QMUL. Сами JPG в git не входят (лицензия Unsplash):
  в репозитории лежит `PROVENANCE.json` с автором и `source_url` каждого кадра,
  по нему файлы скачиваются заново.
- FlickrLogos-47 — 500 кадров из `train/no-logo` (доступно 3 000).
- `za_synth` — 60 уличных фонов без вклейки.

### Лица (для полноты)

Проект также использует **BFW** (800 человек, 8 подгрупп, 5 фолдов) и **RFW**
(4 этнические группы по 6 000 пар). Правила и ограничения — `docs/PROTOCOL.md`,
§3.2. Африканских брендов в этих наборах нет: это наборы лиц, а не логотипов.

## 3. Африканские бренды по наборам

| Набор | Кол-во | Кто именно |
|---|---:|---|
| **LogoDet-3K** | **14** | Nando’s, Mugg & Bean, Woolworths (South Africa), Massmart, Makro, Panarotti’s, Pronutro, Futurelife SmartFood, Appletiser, Carling Black Label, Nairobi Java House, Sasini, Afriquia, Cresta |
| **OSLD** | **4 в галерее 12K / 1 в тесте 500** | Галерея: Clover, Ceres Juices, Carling Black Label, African Treehouse. В 500-брендовом тесте — только `clover`. |
| **LITW** | **0** | `africola` — немецкая Afri-Cola; `eko`, `keli`, `jet`, `sapinda` — неоднозначные/не африканские. |
| **QMUL-OpenLogo** | **0** | Только глобальные бренды. |
| **FlickrLogos-47** | **0** | Только глобальные бренды. |
| **`za_logos`** | **133** | Южноафриканское ядро: MTN, Nando’s, Pick n Pay, Shoprite, Superspar, Wimpy, Vodacom, Telkom, DStv, Capitec, Nedbank, Absa, Standard Bank, Woolworths, Makro, Massmart, Mugg & Bean и др. Полный список — ниже. |
| **`za_synth`** | **130** | Те же южноафриканские бренды, что в `za_logos`, кроме отбракованных мелких логотипов. |
| **`african_brands_dataset`** | **42** | Absa, Access Bank, Capitec, Cell C, **Checkers**, Chicken Republic, Co-operative Bank, DStv, Dangote, Ecobank, Engen, Equity Bank, Ethiopian Airlines, FNB, FirstBank, GTBank, Glo, Java House, Jumia, Kenya Airways, M-Pesa, MTN, Makro, Melcom, MultiChoice, Nando’s, Nedbank, Oando, Ocean Basket, Old Mutual, Pick n Pay, Safaricom, Sasol, Shoprite, South African Airways, Standard Bank, Steers, Telkom, UBA, Vodacom, Woolworths, Zenith Bank |

### Что важно

- В **LogoDet-3K** 14 африканских брендов есть в сырых 3 000, но в проектную
  выборку 48 брендов они не входят — в прогонах `logodet_ens_k3` их не было.
- В **OSLD** африканские бренды есть в полной галерее 12 140 классов, но не в
  тестовых 500 (кроме `clover`). `shoprite` в OSLD — это **US ShopRite**, а не
  южноафриканский Shoprite; `checkers_industrial_safety_products` — не Checkers;
  `castle_couture` / `castle_creations` — не Castle Lager.
- В **LITW** африканских брендов нет; `africola` — немецкая Afri-Cola.
- `za_logos` / `za_synth` — это **южноафриканский рынок**, а не 133 бренда
  африканского происхождения: в категории Commons есть и локальные
  подразделения глобальных компаний (например, SAP). Для задачи «бренды ЮАР»
  это подходит; для задачи «африканские бренды по происхождению» — нет.
- **Checkers** есть только в `african_brands_dataset`.
- **Castle Lager** нет ни в одном наборе — его нужно собирать отдельно.
- `african_brands_dataset` ещё пополняется, поэтому 42 — текущее число, не
  финальное; манифеста у него пока нет.

## 4. Полные списки

<details>
<summary><b>`za_logos`: 133 бренда</b></summary>

`absa`, `accelerit`, `ackermans`, `advtech`, `aerosud`, `african_bank_investments_in`, `african_rainbow_minerals`, `afrokaans`,
`agenda_debate`, `airlink`, `anglo_american`, `armscor`, `atomic_access`, `axxess_africa`, `bfs_finance`, `bidorbuy`,
`bidvest`, `bitco`, `blaq_rebel_br_corps`, `bob_shop`, `boe_stockbrokers`, `calendarshop`, `cape`, `cape_town_film_studios`,
`capitec_bank`, `cell_c`, `cellc_crafted`, `cellcchangeyourworld`, `cibecs`, `clover`, `cmcnetworks`, `comair`,
`concor`, `contentstudio`, `coolhost`, `cornubia`, `coronation_fund_managers`, `cybatar`, `defy`, `desamark`,
`digicall`, `dischem`, `dove_air`, `dreamcelsius_africa`, `dsp_film`, `dstv`, `dynamic_levels`, `em`,
`emblemredish`, `esapartner_and`, `euro_bath`, `exclusivebooks`, `fabulous_flowers_and_gifts`, `fastjet_and`, `finery_gin`, `for_gemsbok_africa`,
`framed_bash`, `frankie_pappas`, `froggie`, `gatela_pele`, `gawulas`, `gawulas_and`, `gbsh_consult`, `glazba`,
`glc`, `glc_r`, `granitewms`, `gs_insurance`, `hakware`, `hdm_auto_electrical_parts`, `hi`, `illovo_sugar_africa`,
`islandofficefurniture`, `kalashnikovv_gallery_designed_by_tanya_page`, `kalashnikovv_gallery_display_window_and_braamfontein`, `khetha`, `kulula`, `kwikspar`, `la_pat_foods`, `lit_candle_co`,
`lp`, `magoven_io`, `mail_guardian`, `makro`, `makro_evolution`, `mango_airline`, `marcazona`, `marmaduke_properties`,
`massmart`, `mdlsee`, `mediclinic`, `megchem`, `megchem_fa`, `mincap`, `momentum_investments`, `momentum_metropolitan`,
`mondi`, `mrblue`, `mtn`, `mugg_bean`, `nandos`, `natal_building_society`, `nedbank`, `olarm`,
`pick_n_pay`, `primedia_broadcasting`, `red_espresso`, `sabs`, `sap`, `sap_mall`, `sasfin`, `shoprite`,
`shopstar_pe_blanco`, `sibanye_gold`, `sibanye_stillwater`, `sling_aircraft`, `south_africa_transnet`, `south_african_airways`, `south_african_news_media`, `standard_bank`,
`supabet`, `supersonic_fibre`, `superspar`, `suppple`, `takealot`, `telkom`, `vodacom`, `vox_telecom`,
`whlreg`, `wimpy`, `woolworths_south_africa`, `zaiq`, `zoopy`

</details>

<details>
<summary><b>`african_brands_dataset`: 42 бренда</b></summary>

`Absa`, `Access_Bank`, `Capitec`, `Cell_C`, `Checkers`, `Chicken_Republic`, `Co-operative_Bank`, `DStv`, `Dangote`, `Ecobank`, `Engen`, `Equity_Bank`, `Ethiopian_Airlines`, `FNB`, `FirstBank`, `GTBank`, `Glo`, `Java_House`, `Jumia`, `Kenya_Airways`, `M-Pesa`, `MTN`, `Makro`, `Melcom`, `MultiChoice`, `Nando_s`, `Nedbank`, `Oando`, `Ocean_Basket`, `Old_Mutual`, `Pick_n_Pay`, `Safaricom`, `Sasol`, `Shoprite`, `South_African_Airways`, `Standard_Bank`, `Steers`, `Telkom`, `UBA`, `Vodacom`, `Woolworths`, `Zenith_Bank`

</details>

## 5. Источники

1. Su H., Zhu X., Gong S. Open Logo Detection Challenge. BMVC, 2018.
2. Romberg S., Pueyo L. G., Lienhart R., van Zwol R. Scalable Logo Recognition in Real-World Images. ICMR, 2011.
3. Wang J. et al. LogoDet-3K: A Large-Scale Image Dataset for Logo Detection. ACM TOMM, 2022. arXiv:2008.05359.
4. Bastan M., Wu H.-Y., Cao T., Kota B., Tek M. Large Scale Open-Set Deep Logo Detection. arXiv:1911.07440, 2019.
5. Tüzkö A., Herrmann C., Manger D., Beyerer J. Open Set Logo Detection and Retrieval. VISAPP, 2018. arXiv:1710.10891.
6. Logos In The Wild dataset. Zenodo record 5101018; очистка — `ilmonteux/logohunter`.
7. Wikimedia Commons. Category: Logos of companies of South Africa.
8. Charlottev. Google Street View images by country (HuggingFace), лицензия MIT.
