from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from main import prep_data

from result_obj import Results

NR_RUNS = 11


def idf_transform(x_train, x_test):
    idf_transformer = TfidfTransformer()
    idf_transformer.fit(x_train)
    return idf_transformer.transform(x_train), idf_transformer.transform(x_test)


def test_rf():
    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=4, nr_features=300)
    for _ in range(NR_RUNS):
        classifier = RandomForestClassifier(n_estimators=285, max_features=1, ccp_alpha=0.004)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'Random forest', False))
    print_median_result(results)

    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=8, nr_features=360)
    for _ in range(NR_RUNS):
        classifier = RandomForestClassifier(n_estimators=250, max_features=1, ccp_alpha=0.002)
        x_train, x_test = idf_transform(x_train, x_test)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'Random forest', True))
    print_median_result(results)


def test_nb():
    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=4, nr_features=611)
    for _ in range(NR_RUNS):
        classifier = MultinomialNB(alpha=0.32)
        x_train, x_test = idf_transform(x_train, x_test)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'NB', False))
    print_median_result(results)

    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=4, nr_features=636)
    for _ in range(NR_RUNS):
        classifier = MultinomialNB(alpha=0.18)
        x_train, x_test = idf_transform(x_train, x_test)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'NB', True))
    print_median_result(results)


def test_classification_tree():
    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=3, nr_features=9)
    for _ in range(NR_RUNS):
        classifier = DecisionTreeClassifier(ccp_alpha=0.0001)
        x_train, x_test = idf_transform(x_train, x_test)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'Classification tree', False))
    print_median_result(results)

    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=10, nr_features=11)
    for _ in range(NR_RUNS):
        classifier = DecisionTreeClassifier(ccp_alpha=0.008)
        x_train, x_test = idf_transform(x_train, x_test)
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'Classification tree', True))
    print_median_result(results)


def test_log_regression():
    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=False, min_df=5, nr_features=158)
    for _ in range(NR_RUNS):
        classifier = LogisticRegression(C=5.1, solver='saga', penalty='l1')
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'log_regression', False))
    print_median_result(results)

    results = []
    x_train, y_train, x_test, y_test = prep_data(bigram=True, min_df=10, nr_features=264)
    for _ in range(NR_RUNS):
        classifier = LogisticRegression(C=8.2, solver='saga', penalty='l1')
        classifier.fit(x_train, y_train)
        predicted_classes = classifier.predict(x_test)
        results.append(Results(y_test, predicted_classes, 'log_regression', True))
    print_median_result(results)


def print_median_result(results_list: [Results]):
    results_list.sort(key=lambda results: results.accuracy)
    print(str(results_list[int((NR_RUNS - 1) / 2)]))


if __name__ == '__main__':
    test_rf()
    test_nb()
    test_classification_tree()
    test_log_regression()
