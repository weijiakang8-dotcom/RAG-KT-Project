# 数据字典

数据集：`dermamnist_c`

| 列 | 类型 | 非空 | 唯一值 | 缺失率 | 最小值 | 最大值 | 示例 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lesion_id | str | 10015 | 7470 | 0.00% | nan | nan | HAM_0000118; HAM_0002730; HAM_0001466 |
| image_id | str | 10015 | 10015 | 0.00% | nan | nan | ISIC_0027419; ISIC_0026769; ISIC_0025661 |
| dx | str | 10015 | 7 | 0.00% | nan | nan | nv(6705); mel(1113); bkl(1099); bcc(514); akiec(327); vasc(1 |
| dx_type | str | 10015 | 4 | 0.00% | nan | nan | histo(5340); follow_up(3704); consensus(902); confocal(69) |
| age | float64 | 9958 | 18 | 0.57% | 0.0 | 85.0 | 80.0; 75.0; 60.0 |
| sex | str | 10015 | 3 | 0.00% | nan | nan | male(5406); female(4552); unknown(57) |
| localization | str | 10015 | 15 | 0.00% | nan | nan | scalp; ear; face |
| dataset | str | 10015 | 4 | 0.00% | nan | nan | vidir_molemax(3954); vidir_modern(3363); rosendahl(2259); vi |
| split | str | 10015 | 3 | 0.00% | nan | nan | train(8208); test(1232); val(575) |