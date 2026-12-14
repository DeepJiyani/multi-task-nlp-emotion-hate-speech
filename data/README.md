# Data

The datasets are not included in this repository (they are large and owned by their authors). Download them and place them in this folder with these exact names:

| File | Dataset | Source |
|---|---|---|
| `emotions.csv` | Emotions dataset: 416,809 English texts labelled with 6 emotions (columns: `text`, `label`) | Kaggle: https://www.kaggle.com/datasets/nelgiriyewithana/emotions |
| `labeled_data.csv` | Hate speech and offensive language dataset (Davidson et al., 2017): 24,783 tweets (columns include `tweet`, `class`) | GitHub: https://github.com/t-davidson/hate-speech-and-offensive-language (file `data/labeled_data.csv`) |

The Kaggle emotions file is the unsplit version of the Hugging Face dataset `dair-ai/emotion` (same 416,809 texts and labels). Without a Kaggle account you can build it from there:

```python
import pandas as pd
url = "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/unsplit/train-00000-of-00001.parquet"
pd.read_parquet(url)[["text", "label"]].to_csv("data/emotions.csv", index=False)  # needs pyarrow
```

Label meanings used in the notebook:

- `emotions.csv` `label`: 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise
- `labeled_data.csv` `class`: 0 hate speech, 1 offensive language, 2 neither

> Note: the hate speech dataset contains offensive language by nature.
