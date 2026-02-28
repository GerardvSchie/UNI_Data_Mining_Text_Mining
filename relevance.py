import sklearn.feature_selection
from sklearn.feature_extraction.text import CountVectorizer
import os
import numpy as np


def feature_selection(features, labels, selection_value, selection_method='TopX', discrete=True, n_neighbors=0):
    if selection_method != 'TopX' and selection_method == 'AboveX':
        raise NotImplementedError('Please choose one of [ TopX AboveX ] ')

    # selection_method is 'TopX' to select the {selection_value} best features or 'AboveX' to select all features with MI above {selection_value}
    if discrete:
        mi = sklearn.feature_selection.mutual_info_classif(features, labels, random_state=0, discrete_features=True)
    else:
        mi = sklearn.feature_selection.mutual_info_classif(features, labels, discrete_features=False,
                                                           n_neighbors=n_neighbors, random_state=0)

    if selection_method == 'TopX':
        indices = list(range(len(mi)))
        best_indices = [x for _, x in sorted(zip(mi, indices), reverse=True)]

        if selection_value <= len(mi):
            best_indices = best_indices[:selection_value]
    elif selection_method == 'AboveX':
        best_indices = [i for i in range(len(mi)) if mi[i] >= selection_value]
    else:
        return

    return best_indices, mi[best_indices]


def read_files():
    training_lines = []
    training_classes = []

    test_lines = []
    test_classes = []

    for root, dirs, files in os.walk("preprocessed_data"):
        # Skip positive
        if not root.__contains__('negative'):
            continue

        for file in files:
            if not file.endswith(".txt"):
                continue

            path = os.path.join(root, file)

            with open(path, encoding="utf-8") as f:
                line = f.readline()

            is_test_data = path.__contains__('fold5')
            class_name = 'deceptive' if path.__contains__('deceptive') else 'truthful'

            if is_test_data:
                test_lines.append(line)
                test_classes.append(class_name)
            else:
                training_lines.append(line)
                training_classes.append(class_name)

    training = {'lines': training_lines, 'classes': training_classes}
    test = {'lines': test_lines, 'classes': test_classes}

    return training, test


def prep_data(bigram, min_df, nr_features):
    (training, test) = read_files()

    if bigram:
        vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=min_df)
    else:
        vectorizer = CountVectorizer(min_df=min_df)

    V = vectorizer.fit_transform(training['lines'])
    names = vectorizer.get_feature_names()
    # print('important words:', np.array(names))
    train_v = V.toarray()[:640, :].clip(min=0, max=1)

    y_train = training['classes']

    # print('word list:', vectorizer.get_feature_names_out())
    indices, mi_scores = feature_selection(train_v, training['classes'], nr_features)
    # print('important words:', np.array(names)[indices])

    t = 0
    d = 0
    for index in indices:
        deceptive_count = np.sum(train_v[:320, index])
        truthful_count = np.sum(train_v[320:, index])

        if deceptive_count > truthful_count and d < 5:
            print('---- deceptive word:', np.array(names)[index], '-----')
            print('deceptive_count:', deceptive_count)
            print('truthful_count:', truthful_count)
            d += 1
        elif deceptive_count < truthful_count and t < 5:
            print('---- truthful word:', np.array(names)[index], '-----')
            print('deceptive_count:', deceptive_count)
            print('truthful_count:', truthful_count)
            t += 1


if __name__ == '__main__':
    prep_data(bigram=True, min_df=10, nr_features=100)
