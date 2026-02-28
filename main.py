import sys

import sklearn.feature_selection
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import sklearn.naive_bayes as nb
from sklearn.naive_bayes import MultinomialNB
import sklearn.linear_model as lm
import sklearn.tree as tree
import sklearn.ensemble as ensemble
import os
from tqdm import tqdm
import numpy as np


def feature_selection(features, labels, selection_value, selection_method='TopX', discrete=True, n_neighbors=0):
    features = features.clip(min=0, max=1)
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

    selected_indices_features = []
    for index in best_indices:
        selected_indices_features.append((index, mi[index]))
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

    V = vectorizer.fit_transform(training['lines'] + test['lines'])
    # names = vectorizer.get_feature_names()
    V = V.toarray().clip(min=0, max=1)
    train_v = V[:640, :]
    test_v = V[640:, :]

    # print('word list:', vectorizer.get_feature_names_out())
    indices, mi_scores = feature_selection(train_v, training['classes'], nr_features)

    # print('important words:', np.array(names)[indices])

    x_train = train_v[:, indices]
    y_train = training['classes']
    x_test = test_v[:, indices]
    y_test = test['classes']
    return x_train, y_train, x_test, y_test


def random_forest_hyperparameter_tuning():
    document_frequencies = [3, 4, 6]
    nr_features = [250, 262, 275, 287, 300]
    for df in document_frequencies:
        x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=df, nr_features=max(nr_features))
        for features in nr_features:
            x_train_set = x_train[:, :features]

            # bigrams: False (RETAKE)
            # document_frequencies: [4]
            # nr_features: [300]
            # rf__ccp_alpha: 0.004
            # rf__max_features: 1
            # rf__n_estimators: 285
            # tfidf__use_idf: True
            # best_score: 0.9078125

            # bigrams: True (RETAKE)
            # document_frequencies = [8]
            # nr_features = [360]
            # rf__ccp_alpha: 0.002
            # rf__max_features: 1
            # rf__n_estimators: 250
            # tfidf__use_idf: True
            # best_score: 0.9125
            parameters = {
                'rf__n_estimators': [275, 285, 300],
                'rf__max_features': [1],
                'rf__ccp_alpha': [0.002, 0.004, 0.006, 0.008],
                'tfidf__use_idf': [True],
            }

            singlegram_pipeline = Pipeline([
                ("tfidf", TfidfTransformer()),
                ("rf", RandomForestClassifier())
            ])

            grid_search = GridSearchCV(singlegram_pipeline, parameters, n_jobs=-1, verbose=1)

            grid_search.fit(x_train_set, y_train)
            best_parameters = grid_search.best_estimator_.get_params()
            parameter_dict = dict()
            for param_name in sorted(parameters.keys()):
                print("\t%s: %r" % (param_name, best_parameters[param_name]))
                parameter_dict[param_name] = best_parameters[param_name]

            print('df:', df, 'nr_features:', features, 'best_score:', grid_search.best_score_)

            # No more features exist
            if features >= len(x_train_set[:]):
                print(f'already reached max of {features} features, next iteration in document frequency')
                break

def naive_bayes_hyperparameter_tuning():
    document_frequencies = [4,5]
    nr_features = [626, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645]

    for df in document_frequencies:
        x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=df, nr_features=max(nr_features))
        for features in nr_features:
            x_train_set = x_train[:, :features]
            x_test_set = x_test[:, :features]

            # Bigrams: False
            # nb__alpha: 0.32
            # nr_features: 611
            # document_frequencies: 4
            # 'tfidf__use_idf': True
            # score: 0.934375

            # Bigrams: True (HIGHER RESOLUTION)
            # nr_features: 636
            # nb__alpha: 0.18
            # document_frequencies: 4
            # tfidf__use_idf: True
            # score: 0.9734375

            parameters = {
                'nb__alpha': [0.15, 0.16, 0.17, 0.18, 0.19,0.2, 0.21, 0.22, 0.23, 0.24,0.25, 0.26,0.27, 0.272, 0.274, 0.276, 0.278, 0.28, 0.282, 0.284, 0.285, 0.286, 0.287, 0.288, 0.289, 0.290, 0.291, 0.292, 0.293, 0.294, 0.295, 0.296, 0.297, 0.298, 0.3, 0.32, 0.34, 0.46, 0.38, 0.40, 0.6, 0.8, 1, 1.2, 1.4, 1.6],
                'tfidf__use_idf': [True, False],
            }

            singlegram_pipeline = Pipeline([
                ("tfidf", TfidfTransformer()),
                ("nb", MultinomialNB())
            ])

            grid_search = GridSearchCV(singlegram_pipeline, parameters, n_jobs=-1, verbose=1)

            grid_search.fit(x_train_set, y_train)
            best_parameters = grid_search.best_estimator_.get_params()
            parameter_dict = dict()
            for param_name in sorted(parameters.keys()):
                print("\t%s: %r" % (param_name, best_parameters[param_name]))
                parameter_dict[param_name] = best_parameters[param_name]

            print('df:', df, 'nr_features:', features, 'best_score:', grid_search.best_score_)

            # No more features exist
            if features >= len(x_train_set[:]):
                print(f'already reached max of {features} features, next iteration in document frequency')
                break

def classification_trees_hyperparameter_tuning():
    document_frequencies = [10]
    nr_features = [11]
    for i in range(5):
        for df in document_frequencies:
            x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=df, nr_features=max(nr_features))
            for features in nr_features:
                x_train_set = x_train[:, :features]
                x_test_set = x_test[:, :features]

            # Bigrams: False
            # cct__ccp_alpha: 0.0001
            # nr_features: 9
            # document_frequencies: 3
            # 'tfidf__use_idf': True
            # score: 0.7828125

            # Bigrams: True
            # nr_features: 11
            # cct__ccp_alpha: 0.008
            # document_frequencies: 10
            # tfidf__use_idf: True
            # score: 0.7703125

                parameters = {
                    'cct__ccp_alpha': [0.008],
                    'tfidf__use_idf': [True, False],
                }

                singlegram_pipeline = Pipeline([
                    ("tfidf", TfidfTransformer()),
                    ("cct", tree.DecisionTreeClassifier())
                ])

                grid_search = GridSearchCV(singlegram_pipeline, parameters, n_jobs=-1, verbose=1)

                grid_search.fit(x_train_set, y_train)
                best_parameters = grid_search.best_estimator_.get_params()
                parameter_dict = dict()
                for param_name in sorted(parameters.keys()):
                    print("\t%s: %r" % (param_name, best_parameters[param_name]))
                    parameter_dict[param_name] = best_parameters[param_name]

                print('df:', df, 'nr_features:', features, 'best_score:', grid_search.best_score_)

                # No more features exist
                if features >= len(x_train_set[:]):
                    print(f'already reached max of {features} features, next iteration in document frequency')
                    break

def log_regression_hyperparameter_tuning():
    document_frequencies = [5]
    nr_features = [158] # 160 or 170 (values in between don't work)
    for i in range(10):
        for df in document_frequencies:
            x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=df, nr_features=max(nr_features))
            for features in nr_features:
                x_train_set = x_train[:, :features]
                x_test_set = x_test[:, :features]

            # bigram = False
            # lm__C: 5.1
            # lm__solver: 'saga'
            # df: 5
            # nr_features: 158  \\ 160 or 170 (values in between don't work)
            # best_score: 0.87 ish

            # bigram: True
            # lm__C: 8.2 (between 6.0 and 8.0 with an average of 7.2 over 10 runs)
            # lm__penalty: 'l1'
            # lm__solver: 'saga'
            # df: 10 \\ seems to be optimal still
            # nr_features: 264 \\ best values seem to be between 540 and 550
            # best_score: 0.856 ish
                parameters = {
                    'lm__penalty': ['l1'],
                    'lm__C': [5.1],
                    'lm__solver': ['saga'], # 'liblinear', 'saga'
                }

                singlegram_pipeline = Pipeline([
                    ("tfidf", TfidfTransformer()),
                    ("lm", lm.LogisticRegression())
                ])

                grid_search = GridSearchCV(singlegram_pipeline, parameters, n_jobs=-1, verbose=1)

                grid_search.fit(x_train_set, y_train)
                best_parameters = grid_search.best_estimator_.get_params()
                parameter_dict = dict()
                for param_name in sorted(parameters.keys()):
                    print("\t%s: %r" % (param_name, best_parameters[param_name]))
                    parameter_dict[param_name] = best_parameters[param_name]

                print('df:', df, 'nr_features:', features, 'best_score:', grid_search.best_score_)

                # No more features exist
                if features >= len(x_train_set[:]):
                    print(f'already reached max of {features} features, next iteration in document frequency')
                    break



if __name__ == '__main__':
    random_forest_hyperparameter_tuning()
    sys.exit()

    x_train, y_train, x_test, y_test = prep_data(bigram=True)

    bigram_pipeline = Pipeline([
        ("vect", CountVectorizer(ngram_range=(1, 2))),
        ("tfidf", TfidfTransformer()),
        # ('NB', pipeline_NB)
    ])

    # CountVectorizer(ngram_range=(1, 2)

    x_train, y_train, x_test, y_test = prep_data()
    model = trainClassificationTree(x_train, y_train, 0)
    results = model.predict(x_test)
    # quality = getQuality(results, y_test)



