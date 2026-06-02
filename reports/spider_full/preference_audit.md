# QueryForge Preference Audit

| signal | value |
| --- | --- |
| preference rows | 690 |
| duplicate pairs | 0 |
| mean score margin | 1.2304 |
| min score margin | 1.0000 |
| max score margin | 2.0000 |

## Source Pairs

| source pair | count |
| --- | --- |
| gold>sample_3 | 216 |
| gold>sample_2 | 170 |
| gold>sample_1 | 152 |
| gold>sample_0 | 152 |

## Top Databases

| db_id | pairs |
| --- | --- |
| college_2 | 50 |
| movie_1 | 47 |
| bike_1 | 42 |
| allergy_1 | 40 |
| store_1 | 34 |
| inn_1 | 30 |
| small_bank_1 | 25 |
| csu_1 | 24 |
| customers_card_transactions | 21 |
| chinook_1 | 21 |
| formula_1 | 21 |
| customers_and_invoices | 20 |
| student_assessment | 19 |
| flight_1 | 15 |
| apartment_rentals | 14 |

## Read

- The preference set is small relative to Spider train because only candidate sets with a clean chosen/rejected separation are retained.
- Before trying DPO, inspect whether the rejected candidates are diverse enough and whether score margin is too coarse.
