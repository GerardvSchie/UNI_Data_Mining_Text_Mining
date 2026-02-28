def statisticalTest(y_predicted, y_true):
    pass


class NaiveBiasClassifier:
    def fit(self, x_train, y_train, x_test, y_test):
        model = trainNaiveBayes(x_train, y_train)
        results = model.predict(x_test)
        return statisticalTest(results, y_test)

def pipeline_LogRegression(lam, x_train, y_train, x_test, y_test):
    model = trainLogRegressionLasso(x_train, y_train, lam)
    results = model.predict(x_test)
    return statisticalTest(results, y_test)

def pipeline_ClassificationTree(alpha, x_train, y_train, x_test, y_test):
    model = trainClassificationTree(x_train, y_train, alpha)
    results = model.predict(x_test)
    return statisticalTest(results, y_test)

def pipeline_RandomForest(n_trees, n_features, alpha, x_train, y_train, x_test, y_test):
    model = trainRandomForest(x_train, y_train, n_trees, n_features, alpha)
    results = model.predict(x_test)
    return statisticalTest(results, y_test)

def trainNaiveBayes(X, y, alpha=1):
    model = nb.MultinomialNB(alpha=alpha)
    model.fit(X, y)
    return model


def trainLogRegressionLasso(X, y, lam):
    model = lm.LogisticRegression(penalty="l1",C = 1/lam, solver='saga')
    model.fit(X,y)
    return model


def trainClassificationTree(X, y, alpha):
    model = tree.DecisionTreeClassifier(ccp_alpha=alpha)
    model.fit(X,y)
    return model


def trainRandomForest(X, y, n_trees, n_features, alpha):
    model = ensemble.RandomForestClassifier(n_estimators=n_trees, max_features=n_features, ccp_alpha=alpha)
    model.fit(X, y)
    return model


def test_model():
    #  To test models. This should typically return class [3]
    rng = np.random.RandomState(1)
    X = rng.randint(5, size=(6,100))
    y = np.array([1,2,3,4,5,6])
    model = trainRandomForest(X, y, n_trees=10, n_features=10, alpha=0.05)
    print(model.predict(X[2:3]))