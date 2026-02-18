# -------------------------------------------------------------------------
# AUTHOR: Nicholas Barkero
# FILENAME: decision_tree.py
# SPECIFICATION: Reads a contact_lens.csv dataset and builds a decision tree based on .csv
# FOR: CS 4210- Assignment #1
# TIME SPENT: [4.30 hours]
# -----------------------------------------------------------*/

# IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas. You have to work here only with standard
# dictionaries, lists, and arrays

# importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv
db = []
X = []
Y = []

# reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i > 0:  # skipping the header
            db.append(row)
            print(row)  # Debugging print to verify data load

age_map = {"Young": 1, "Prepresbyopic": 2, "Presbyopic": 3}
spectacle_map = {"Myope": 1, "Hypermetrope": 2}
astigmatism_map = {"No": 1, "Yes": 2}
tear_map = {"Reduced": 1, "Normal": 2}

for row in db:
    feature_row = []

    # Age (Column 0)
    feature_row.append(age_map.get(row[0], 0))

    # Spectacle Prescription (Column 1)
    feature_row.append(spectacle_map.get(row[1], 0))

    # Astigmatism (Column 2)
    feature_row.append(astigmatism_map.get(row[2], 0))

    # Tear Production Rate (Column 3)
    feature_row.append(tear_map.get(row[3], 0))

    X.append(feature_row)

# encode the original categorical training classes into numbers and add to the vector Y.
# Class Mapping: Yes=1, No=2
class_map = {"Yes": 1, "No": 2}

for row in db:
    # Recommended Lenses (Column 4)
    Y.append(class_map.get(row[4], 0))

clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=2)
clf = clf.fit(X, Y)

# plotting decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes', 'No'], filled=True,
               rounded=True)
plt.show()