import time 
import cv2 
import numpy as np 
from pathlib import Path 
import matplotlib.pyplot as plt 
from skimage.feature import hog 
from sklearn.decomposition import PCA 

pca = PCA(n_components=512)


def get_features(data_dir):
    data = np.load(f"{data_dir}/hog_features.npz")
    return (data["X"], data["y"], data["paths"])

def extract_features(data_dir: str, fit_PCA=False):
    start_time = time.time()

    print(f"extracting {data_dir}...")

    X = []
    y = []
    paths = []

    directory = Path(data_dir)
    i=0
    for class_dir in sorted(directory.iterdir()):
        if str(class_dir) == f"{data_dir}/hog_features.npz":
            continue
        i += 1
        classes = sum(1 for item in directory.iterdir() if item.is_dir())

        print(f"\033[1;33m\r{i:>3}/{classes}  ", end="[")
        for j in range(i):
            print(end="|")
        for j in range(classes-i):
            print(end=" ")
        print("]")

        label = class_dir.name

        for j, image_path in enumerate(sorted(class_dir.iterdir())):
            print(end=f"\033[2K {j:>4}\r", flush=True)
            features = get_hog(image_path)

            X.append(features.astype(np.float32))
            y.append(label)
            paths.append(f"{image_path}")
        print(end="\033[F")

    X = np.array(X, dtype=np.float32)
    if fit_PCA:
        print("\nRunning PCA fit_transform on traning data for compression...")
        X = pca.fit_transform(X)
    else:
        print("\nRunning PCA transform for compression...")
        X = pca.transform(X)

    print("saving...")
    np.savez_compressed(f"{data_dir}/hog_features.npz", X=X, y=y, paths=paths)
    print(f"done!\nshape: {X.shape}\nfinished in {time.time()-start_time:.2f}s\n\033[0m")

def get_hog(image_path, visualize=False):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (128, 128))

    if visualize:
        features, hog_image = hog(
                image,
                orientations=9,
                pixels_per_cell=(10, 10),
                cells_per_block= (2, 2),
                visualize=True,
                feature_vector=True,
                )

        plt.figure(figsize=(8, 8))

        plt.subplot(1, 2, 1)
        plt.imshow(image, cmap="gray")
        plt.title("Original Image")

        plt.subplot(1, 2, 2)
        plt.imshow(hog_image, cmap="gray")
        plt.title("HOG Features")

        plt.show()

    return hog(
            image,
            orientations=9,
            pixels_per_cell=(10, 10),
            cells_per_block= (2, 2),
            visualize=False,
            feature_vector=True
            )
