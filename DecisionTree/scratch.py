import numpy as np

X = np.array([[2, 60], [4, 70], [6, 90], [7, 85], [3, 80], [8, 95]])
y = np.array([0, 0, 1, 1, 0, 1])


def wait():
    # input("Press enter to continue ...")
    pass


def gini(y):
    classes, counts = np.unique(y, return_counts=True)
    print("Calculating Gini for ", y)
    print(classes, counts)
    probs = counts / counts.sum()
    print(probs)
    wait()
    return 1 - np.sum(probs**2)


def split(X, y, feature_index, threshold):
    print("Feature Index Value ", X[:, feature_index])

    left_mask = X[:, feature_index] <= threshold
    right_mask = X[:, feature_index] > threshold

    print("Left ", left_mask)
    print("Right ", right_mask)
    wait()

    print("Left Masked Data : ", X[left_mask])
    print("Right Masked Data : ", X[right_mask])
    print("Y Left Mask : ", y[left_mask])
    print("Y Right Mask : ", y[right_mask])
    wait()
    return X[left_mask], X[right_mask], y[left_mask], y[right_mask]


def best_split(X, y):
    best_gini = 1
    best_feature, best_thresh = None, None

    for feature_index in range(X.shape[1]):
        print("#" * 30)
        print("Feature Index : ", feature_index)
        thresholds = np.unique(X[:, feature_index])
        print("Thresholds : ", thresholds)
        wait()
        for threshold in thresholds:
            _, _, y_left, y_right = split(X, y, feature_index, threshold)
            if len(y_left) == 0 or len(y_right) == 0:
                continue
            gini_split = (
                len(y_left) * gini(y_left) + len(y_right) * gini(y_right)
            ) / len(y)
            print("Gini Split Value is ", gini_split)
            wait()
            if gini_split < best_gini:
                best_gini = gini_split
                best_feature, best_thresh = feature_index, threshold

    return best_feature, best_thresh


def build_tree(X, y, depth=0, max_depth=2):
    if len(np.unique(y)) == 1 or depth == max_depth:
        return np.argmax(np.bincount(y))

    feature, threshold = best_split(X, y)
    if feature is None:
        return np.argmax(np.bincount(y))

    X_left, X_right, y_left, y_right = split(X, y, feature, threshold)
    left_tree = build_tree(X_left, y_left, depth + 1, max_depth)
    right_tree = build_tree(X_right, y_right, depth + 1, max_depth)

    return (feature, threshold, left_tree, right_tree)


# Prediction
def predict(tree, x):
    if not isinstance(tree, tuple):
        return tree
    feature, threshold, left_tree, right_tree = tree
    if x[feature] <= threshold:
        return predict(left_tree, x)
    else:
        return predict(right_tree, x)


# Build the tree
tree = build_tree(X, y, max_depth=2)
print("Decision Tree:", tree)

# Test prediction
sample = np.array([2, 33])  # 5 hours, 88% attendance
print("Prediction:", predict(tree, sample))
