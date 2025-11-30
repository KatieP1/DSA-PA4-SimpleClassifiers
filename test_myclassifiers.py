# pylint: skip-file
import numpy as np
from scipy import stats
import mysklearn.myutils as utils

from mysklearn.mysimplelinearregressor import MySimpleLinearRegressor
from mysklearn.myclassifiers import MySimpleLinearRegressionClassifier,\
    MyKNeighborsClassifier,\
    MyDummyClassifier

# note: order is actual/received student value, expected/solution
def test_simple_linear_regression_classifier_fit():
    # tests if the regessor, slope, and intercept is set when creating the linear regression classifier object

    # creates training data for x and y values
    X_train = [[val] for val in range(0, 100)]
    y_train = [2 * x[0] + np.random.normal(0,25) for x in X_train]

    myLin = MySimpleLinearRegressionClassifier(discretizer = utils.my_discretizer) # sets the classifier to be my_discretizer, with classifications "high" and "low"
    myLin.fit(X_train, y_train)
    
    assert myLin.regressor is not None # checks if the linear regressor is set (linear regression classifier calls the standard linear regressor) 
    assert myLin.regressor.slope is not None # checks if the slope and intercept is set given the x and y data
    assert myLin.regressor.intercept is not None


def test_simple_linear_regression_classifier_predict():
    # checks if the correct classifier is predicted using the linear regression classifier

    test_regressor = MySimpleLinearRegressor(slope = 2, intercept = 0) # ensures the slope and intercept is set for easier desk calculation
    myLin = MySimpleLinearRegressionClassifier(discretizer = utils.my_discretizer, regressor = test_regressor)
    X_test = [[10], [50]] 
    # 2 * 10 + 0 = 20 (low)
    # 2 * 50 + 0 = 100 (high)
    assert myLin.predict(X_test) == ["low", "high"]

    test_regressor = MySimpleLinearRegressor(slope = 1, intercept = 30)
    myLin = MySimpleLinearRegressionClassifier(discretizer = utils.my_discretizer, regressor = test_regressor)
    X_test = [[30], [40]]
    # 1 * 30 + 30 = 60 (low)
    # 1 * 40 + 30 = 70 (low)
    assert myLin.predict(X_test) == ["low", "low"]


def test_kneighbors_classifier_kneighbors():
    # checks if the correct distances and kNN indices are calculated using kNN classification

    # example #1  (4 instances)
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    X_test = [[0.5, 0]]
    mykNN = MyKNeighborsClassifier()
    mykNN.fit(X_train_class_example1, y_train_class_example1)
    distances, neighbor_indices = mykNN.kneighbors(X_test)

    assert np.allclose(distances, [[0.17, 0.5, 0.5]]) # checks if the distances between the kNN and tested x-values is corrected
    assert neighbor_indices == [[2,1,3]] # checks if the closest kNN indices are the same as predicted

    # example #2 (8 instances)
    # assume normalized
    X_train_class_example2 = [
            [3, 2],
            [6, 6],
            [4, 1],
            [4, 4],
            [1, 2],
            [2, 0],
            [0, 3],
            [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

    X_test = [[2, 3]]
    mykNN.fit(X_train_class_example2, y_train_class_example2)
    distances, neighbor_indices = mykNN.kneighbors(X_test)

    assert np.allclose(distances, [[1.414, 1.414, 2.0]], atol= 0.01) # atol needed to be set due to rounding differences between desk calculation and predicted
    assert neighbor_indices == [[0, 4, 6]]

    # from Bramer
    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
        [0.8, 6.3],
        [1.4, 8.1],
        [2.1, 7.4],
        [2.6, 14.3],
        [6.8, 12.6],
        [8.8, 9.8],
        [9.2, 11.6],
        [10.8, 9.6],
        [11.8, 9.9],
        [12.4, 6.5],
        [12.8, 1.1],
        [14.0, 19.9],
        [14.2, 18.5],
        [15.6, 17.4],
        [15.8, 12.2],
        [16.6, 6.7],
        [17.4, 4.5],
        [18.2, 6.9],
        [19.0, 3.4],
        [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
            "-", "-", "+", "+", "+", "-", "+"]
    
    X_test = [[9.1, 11]]
    mykNN = MyKNeighborsClassifier(n_neighbors=5) # in the exercise solution in Bramer, 5 nearest neighbors are found
    mykNN.fit(X_train_bramer_example, y_train_bramer_example)
    distances, neighbor_indices = mykNN.kneighbors(X_test)
    assert np.allclose(distances, [[0.608, 1.237, 2.202, 2.802, 2.915]], atol= 0.01)
    assert neighbor_indices == [[6, 5, 7, 4, 8]]


def test_kneighbors_classifier_predict():
    # checks to see if the correct classifier to set using the kNN classification

    # example #1  (4 instances)
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    X_test = [[0.5, 0]]
    mykNN = MyKNeighborsClassifier()
    mykNN.fit(X_train_class_example1, y_train_class_example1)
    assert mykNN.predict(X_test) == ["good"] # checks if the correct classification is set (most frequent y-value out of the kNN)

    # example #2 (8 instances)
    # assume normalized
    X_train_class_example2 = [
            [3, 2],
            [6, 6],
            [4, 1],
            [4, 4],
            [1, 2],
            [2, 0],
            [0, 3],
            [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]
    X_test = [[2, 3]]
    mykNN.fit(X_train_class_example2, y_train_class_example2)
    assert mykNN.predict(X_test) == ["yes"]

    # from Bramer
    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
        [0.8, 6.3],
        [1.4, 8.1],
        [2.1, 7.4],
        [2.6, 14.3],
        [6.8, 12.6],
        [8.8, 9.8],
        [9.2, 11.6],
        [10.8, 9.6],
        [11.8, 9.9],
        [12.4, 6.5],
        [12.8, 1.1],
        [14.0, 19.9],
        [14.2, 18.5],
        [15.6, 17.4],
        [15.8, 12.2],
        [16.6, 6.7],
        [17.4, 4.5],
        [18.2, 6.9],
        [19.0, 3.4],
        [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
            "-", "-", "+", "+", "+", "-", "+"]
    
    X_test = [[9.1, 11]]
    mykNN = MyKNeighborsClassifier(n_neighbors=5)
    mykNN.fit(X_train_bramer_example, y_train_bramer_example)
    assert mykNN.predict(X_test) == ["+"]
    

def test_dummy_classifier_fit():
    # checks to see if the most frequent y-value is found

    X_train = [[val] for val in range(0, 100)] 
    myDummy = MyDummyClassifier()

    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == "yes" # since 70% of y-values is "yes"
    
    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == "no" # since 60% of y-values is "no"

    y_train = list(np.random.choice([1, 2, 3], 100, replace = True, p = [0.2, 0.1, 0.7]))
    myDummy.fit(X_train, y_train)
    assert myDummy.most_common_label == 3 # since 70% of y-values is 3


def test_dummy_classifier_predict():
    # checks to see if classifier for X-tests are set to most frequent y-value in y-train

    X_train = [[val] for val in range(0, 100)] # X_train doesn't technically matter when predicting y-value
    myDummy = MyDummyClassifier()

    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p=[0.7, 0.3]))
    myDummy.fit(X_train, y_train)
    X_test = [[150], [200]]
    assert myDummy.predict(X_test) == ["yes", "yes"] # since most frequent y-value is "yes", predicted y is set to "yes"
    
    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    myDummy.fit(X_train, y_train)
    X_test = [[-30]]
    assert myDummy.predict(X_test) == ["no"] # since most frequent y-value is "no", predicted y is set to "no"
    

    y_train = list(np.random.choice([1, 2, 3], 100, replace = True, p = [0.2, 0.1, 0.7]))
    myDummy.fit(X_train, y_train)
    X_test = [[0], [200]]
    assert myDummy.predict(X_test) == [3, 3] # since most frequent y-value is 3, predicted y is set to 3 
    
