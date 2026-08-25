# 数据字典

数据集：`fitzpatrick17k`

| 列 | 类型 | 非空 | 唯一值 | 缺失率 | 最小值 | 最大值 | 示例 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| md5hash | str | 16577 | 16577 | 0.00% | nan | nan | 5e82a45bc5d78bd24ae9202d194423f8; fa2911a9b13b6f8af79cb70093 |
| fitzpatrick_scale | float64 | 16012 | 6 | 3.41% | 1.0 | 6.0 | 2.0(4808); 3.0(3308); 1.0(2947); 4.0(2781); 5.0(1533); 6.0(6 |
| fitzpatrick_centaur | float64 | 15504 | 6 | 6.47% | 1.0 | 6.0 | 1.0(5561); 2.0(3180); 3.0(2934); 4.0(1974); 5.0(1293); 6.0(5 |
| label | str | 16577 | 114 | 0.00% | nan | nan | drug induced pigmentary changes; photodermatoses; dermatofib |
| nine_partition_label | str | 16577 | 9 | 0.00% | nan | nan | inflammatory(10886); malignant epidermal(1352); genodermatos |
| three_partition_label | str | 16577 | 3 | 0.00% | nan | nan | non-neoplastic(12080); malignant(2263); benign(2234) |
| qc | str | 504 | 5 | 96.96% | nan | nan | 1 Diagnostic(348); 5 Potentially(97); 2 Characteristic(32);  |
| url | str | 16536 | 16536 | 0.25% | nan | nan | https://www.dermaamin.com/site/images/clinical-pic/m/minocyc |
| url_alphanum | str | 16577 | 16577 | 0.00% | nan | nan | httpwwwdermaamincomsiteimagesclinicalpicmminocyclinepigmenta |
| path | str | 16577 | 16577 | 0.00% | nan | nan | images/5e82a45bc5d78bd24ae9202d194423f8.jpg; images/fa2911a9 |
| image_available | bool | 16577 | 2 | 0.00% | 0.0 | 1.0 | False(12690); True(3887) |
| url_domain | str | 16536 | 2 | 0.25% | nan | nan | www.dermaamin.com(12631); atlasdermatologico.com.br(3905) |