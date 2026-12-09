
# Final project for CS4315 FA26

dataset at: https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification



## Setup  
1. Download the dataset at: https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification
2. Put archive.zip and place it in repository root
3. run make_dataset.sh (requires 7z cli)



## Build & Run  
```
uv run extract  # extract HOG features
uv run train    # train on data/train
uv run final    # run __init__()
```

