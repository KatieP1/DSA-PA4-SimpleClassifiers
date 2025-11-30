from mysklearn.mypytable import MyPyTable 

def dataset_deep_copy(table):
    """ copies a mypytable object for editing, so if certain rows are deleted (if program deletes rows with NA), the original object
        is still available that contains the NA values
    
    Parameters: 
        table (mypytable object): an object from the mypytable class, used to copy from

    Returns:
        object: a mypytable object that is a deep copy of another mypytable object passed into the method

    """
    copied_col_names = []
    copied_data = []

    
    for item in table.column_names:
        copied_col_names.append(item)
    
    for row in table.data:
        copied_data.append(row)

    new_dataset = MyPyTable(copied_col_names, copied_data)

    return new_dataset


def get_frequency(column):
    """creates a dictionary for the frequency of each unique value in a list
    
    Parameters:
        column (list): a list that contains any values, so this method can find the frequency  of each unique value in the list

    Returns:
        dictionary: a dictionary that has each unique value in the column parameter as a key, and the number of times the unique value appears in the 
                    column paramater list

    """    
    freq = {}

    for value in column:
        if value in freq:
            freq[value] += 1
        else:
            freq[value] = 1

    return freq


def my_discretizer(y_val):
    """returns the classification for a given value, this function is typically used for testing

    Parameters:
        y_val (int): an integer that is used to be converted to a categorical value

    Returns:
        string: a string that represents a continuous value as a categorical attribute
    
    """

    if y_val >= 100:
        return "high"
    else:
        return "low"
    

def distance(x_train, x_test):
    """calculates the euclidean distance formula for kNN classifier

    Parameters:
        x_train (list of int): a list of x-values, representing the predicted points on a graph
        x_test (list of int): a list of x-values, representing the "actual" points on a graph

    Returns:
        int: the distance between all points from x_train to x_test

    """

    return (sum((x_train[x] - x_test[x])** 2 for x in range(len(x_train))))**0.5


def calculate_doe_ratings(mpg):
    """classifies the mpg values to be a rating from the DOE (continuous attribute becomes categorical)
    
    Parameters:
        mpg (int): a value from the mpg column that is converted to a rating per the DOE 

    Returns:
        int: a integer that represents a rating from the DOE that corresponds to the given mpg value
    """

    if mpg >= 45:
        rating = 10
    elif mpg >= 37:
        rating = 9
    elif mpg >= 31:
        rating = 8
    elif mpg >= 27:
        rating = 7
    elif mpg >= 24:
        rating = 6
    elif mpg >= 20:
        rating = 5
    elif mpg >= 17:
        rating = 4
    elif mpg >= 15:
        rating = 3
    elif mpg >= 14:
        rating = 2
    else:
        rating = 1

    return rating