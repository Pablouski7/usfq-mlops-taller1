| run | familia | etapa | run_id | val_ap | val_auc | val_brier | cv_ap_mean | cv_ap_std | fit_s | val_ap_region_amazonia | val_ap_region_costa | val_ap_region_insular | val_ap_region_sierra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-persistencia | persistencia | baseline | 39fd98f82d4c4c8ba6d749d6305d8a64 | 0.2513 | 0.6624 | 0.1523 | 0.1691 | 0.0816 | 0.0 | 0.1292 | 0.172 | nan | 0.3448 |
| baseline-climatologia | climatologia | baseline | c9266b04999c4a5c8619fecf6d4e3658 | 0.4191 | 0.7892 | 0.1028 | 0.2567 | 0.1325 | 0.0 | 0.1746 | 0.3289 | nan | 0.505 |
| logreg-C0.1-balanced | logreg | candidate | 891c6c8ff8534d1fa1476f3831d87280 | 0.4716 | 0.8089 | 0.1998 | 0.3118 | 0.1481 | 0.1951 | 0.2474 | 0.3905 | nan | 0.5603 |
| logreg-C1-sinpeso | logreg | candidate | 4010e6bc63f54cac9998ed4bc7ea0249 | 0.475 | 0.8143 | 0.0914 | 0.3072 | 0.151 | 0.1769 | 0.2358 | 0.4046 | nan | 0.5661 |
| logreg-C1-balanced | logreg | candidate | 1937d0c0841d47a7a355a35afa5c63e7 | 0.4688 | 0.8087 | 0.1986 | 0.3067 | 0.1505 | 0.1771 | 0.2438 | 0.3935 | nan | 0.5552 |
| hgb-lr0.05-d3-i200 | hgb | candidate | c816e9fd3b394984b349a124ac82c8f5 | 0.4444 | 0.796 | 0.0937 | 0.3269 | 0.1201 | 0.52 | 0.2207 | 0.3675 | nan | 0.5215 |
| hgb-lr0.05-d3-i200-balanced | hgb | candidate | 14d64b467bec467d9f6c45500b5bad5c | 0.4539 | 0.8038 | 0.2009 | 0.3338 | 0.1157 | 0.5261 | 0.2209 | 0.3858 | nan | 0.528 |
| hgb-lr0.1-d5-i150-l2 | hgb | candidate | 63b35583db7c4e77bd02fcd4333530aa | 0.4183 | 0.7998 | 0.0958 | 0.303 | 0.1213 | 0.4367 | 0.2004 | 0.3457 | nan | 0.4881 |
| rf-n300-d8-leaf5 | rf | candidate | caace145ec974f60b614077647efbc0a | 0.4604 | 0.8041 | 0.0924 | 0.3418 | 0.1108 | 1.5801 | 0.2082 | 0.3637 | nan | 0.5447 |
| rf-n300-d10-balanced | rf | candidate | 1e87954590ac4b96b44ac92daab1c6db | 0.4499 | 0.8062 | 0.1457 | 0.3356 | 0.1126 | 2.3628 | 0.2047 | 0.3834 | nan | 0.5241 |
| hgb-sin-lluvia | hgb | variant | 04c11686c0b94cfd97c5d4feae6052ec | 0.4236 | 0.7884 | 0.0958 | 0.3166 | 0.1122 | 0.4913 | 0.2082 | 0.3367 | nan | 0.5017 |
| hgb-nowcast-lluvia-t | hgb | variant | f5f4c25a602543d2b2a4db0ca49288c1 | 0.495 | 0.8281 | 0.0893 | 0.3546 | 0.1362 | 0.4805 | 0.227 | 0.4546 | nan | 0.5705 |
