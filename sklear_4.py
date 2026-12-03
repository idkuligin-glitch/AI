import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.tree import plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score, classification_report
)



df = pd.read_csv("school_progress.csv")
df["completed"] = (df["status"]=="completed").astype(int)
x=df[["grade", "attempts", "hours_spent"]]
y=df["completed"]
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(splitter.split(x, y, groups=df["student_id"]))
print(len(set(df["student_id"].iloc[train_idx]) & set(df["student_id"].iloc[test_idx])) > 0)
x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
# l = [1,2,3,5,10]
# model = [DecisionTreeClassifier(max_depth=i, random_state=42) for i in l]
# model.append(DecisionTreeClassifier(random_state=42))
# for i in model:
#     i.fit(x_train,y_train)
# predictions = [[model[i].predict(x_test), model[i].predict(x_train)] for i in range(len(model))]
# accuracy = [
#     score
#     for i in range(len(model))
#     for score in (accuracy_score(y_test, predictions[i][0]), accuracy_score(y_train, predictions[i][1]))
# ]
# # accuracy = [[accuracy_score(y_test, predictions[i][0]), accuracy_score(y_train, predictions[i][1])] for i in range(len(model))]
# data = pd.DataFrame({"models":["1","1","2","2","3","3","5","5","10","10","без ограничения","без ограничения"], "accuracy": accuracy, "type":["test", "train"]*6}).pivot(index="models", columns="type", values="accuracy")
# print(data)
# fig, axis = plt.subplots(1,1,figsize=(12,5))
# axis.plot(data.index, data["train"], marker="o", linewidth=2, label="Train")
# axis.plot(data.index, data["test"], marker="o", linewidth=2, label="Test")
# plt.show()

# dummy = DummyClassifier(strategy="most_frequent")
# dummy.fit(x_train,y_train)
# predict = dummy.predict(x_test)
# print(dummy.classes_)
# print(y_test.nunique())
# print(accuracy_score(y_test,predict))
# tree = DecisionTreeClassifier(max_depth=3, random_state=42)
# tree.fit(x_train,y_train)
# predict2 = tree.predict(x_test)
# print(accuracy_score(y_test,predict2))


# ConfusionMatrixDisplay.from_predictions(
#     y_test,
#     predict2,
#     labels=[0, 1],
#     display_labels=["не completed", "completed"],
# )
# plt.title("Ошибки модели на тестовой выборке")
#
#
# print("Accuracy:", accuracy_score(y_test, predict2))
# print("Precision:", precision_score(y_test, predict2, zero_division=0))
# print("Recall:", recall_score(y_test, predict2, zero_division=0))
# print("F1:", f1_score(y_test, predict2, zero_division=0))
# print("Balanced accuracy:", balanced_accuracy_score(y_test, predict2))
#
# plt.show()
strategies = ['prior', 'most_frequent', 'stratified', 'uniform', 'constant']
dummies = [DummyClassifier(strategy=i, constant=1, random_state=42) for i in strategies]
for i in dummies:
    i.fit(x_train,y_train)
predictions = [i.predict(x_test) for i in dummies]
for i in range(5):
    print(strategies[i], accuracy_score(y_test, predictions[i]))
