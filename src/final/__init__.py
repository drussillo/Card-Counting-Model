from final import data, model, count
from sklearn.metrics import accuracy_score
import numpy as np

def main() -> None:

    # data.get_hog("data/train/k/10.jpg", visualize=True)
    # model.predict_all(test=False)
    # model.predict_all(test=True)
    count.simulate(test=True)
