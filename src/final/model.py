from final import data, count
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib




# valid by default
def predict_all(test: bool):
    clf = load_stacked_model()

    X, y, _ = data.get_features("data/test" if test else "data/valid")

    predictions = clf.predict(X)

    print(" _________________________ ")
    print("|            |            |")
    print("| Prediction |   Label    |")
    print("|____________|____________|")

    for label, pred in zip(y, predictions):
        line = f"|{pred:^12}|{label:^12}|"
        if count.is_counting_error(count.get_rank[label], count.get_rank[pred]):
            line = f"\x1b[41m{line}"
        if pred != label:
            line = f"\033[48;5;208m{line}"
        print(f"{line}\x1b[0m")
    print("|____________|____________|")

    accuracy = accuracy_score(y, predictions)
    print(f"\n\033[1;33m {"Test" if test else "Validation"} accuracy: {accuracy*100:.2f}%\x1b[0m\n")

    counting_error_rate = count.get_counting_error_rate(y, predictions)
    print(f"\n\033[1;33m Counting error rate: {counting_error_rate:.2f}%\x1b[0m\n")


def load_stacked_model():
    return joblib.load("models/stacked_classifier.joblib")


def train_stacked_model(X, y):
    start = time.time()

    print("Creating stacked model...")
    models = [
            ("svm", make_pipeline(
                StandardScaler(),
                LinearSVC(
                    C=0.0001,
                    max_iter=10000,
                    tol=1e-3,
                    random_state=7,
                    verbose=True
                    )
                )),
            ("rf", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                n_jobs=-1,
                verbose=2
                )),
            ("lr", make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    random_state=7,
                    verbose=1
                    )
                ))
            ]
    meta_model = LogisticRegression(max_iter=1000, random_state=7)
    model = StackingClassifier(
            estimators=models,
            final_estimator=meta_model,
            cv=3,
            verbose=2
            )

    print("Fitting model...")
    model.fit(X, y)

    print("Saving at models/classifier.joblib")
    joblib.dump(model, "models/stacked_classifier.joblib")

    print("Finished training")
    print(f"Training time: {time.time()-start:.2f}s")


