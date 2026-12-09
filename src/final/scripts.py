from final import data, model

def extract_all_features():
    data.extract_features("data/train", fit_PCA=True)  # takes long
    data.extract_features("data/test")
    data.extract_features("data/valid")


def train_model():
    X_train, y_train, _ = data.get_features("data/train")
    model.train_stacked_model(X_train, y_train)
