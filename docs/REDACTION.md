# Redaction of stored paths

The training runs stored the Kaggle input path of their data, which contains the name of the Kaggle account that ran them. In the copies in this repository the account segment of these paths was replaced:

```
/kaggle/input/datasets/<account>/wavdisnet-v5-datasets/...  ->  /kaggle/input/datasets/<kaggle-user>/wavdisnet-v5-datasets/...
/kaggle/input/notebooks/<account>/mad-dino-w9-uf/...         ->  /kaggle/input/notebooks/<kaggle-user>/mad-dino-w9-uf/...
```

1022 occurrences in 745 files. No other byte was changed. The analysis code never reads the account name, and `reproduce.py` reproduces every recorded output from the redacted files.
