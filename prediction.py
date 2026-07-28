import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score

def prepare_data():
    data = pd.read_csv("Expanded_data_with_more_features.csv")
    data = data.drop(columns=data.columns[0])  # Drop index column
    data = data.drop(columns=["EthnicGroup"])  # Drop EthnicGroup column
    data = data.dropna(subset=["MathScore", "ReadingScore", "WritingScore"])  # Drop rows with missing target values

    data["ParentEduc"] = data["ParentEduc"].fillna("Unknown")
    data["TestPrep"] = data["TestPrep"].fillna("Unknown")
    data["WklyStudyHours"] = data["WklyStudyHours"].fillna("Unknown")
    data["ParentMaritalStatus"] = data["ParentMaritalStatus"].fillna(data["ParentMaritalStatus"].mode()[0])
    data["PracticeSport"] = data["PracticeSport"].fillna(data["PracticeSport"].mode()[0])
    data["IsFirstChild"] = data["IsFirstChild"].fillna(data["IsFirstChild"].mode()[0])
    data["NrSiblings"] = data["NrSiblings"].fillna(data["NrSiblings"].median())
    data["TransportMeans"] = data["TransportMeans"].fillna(data["TransportMeans"].mode()[0])
    data["ReadingAndWriting"] = data[["ReadingScore", "WritingScore"]].sum(axis=1)
    data["ReadingAndWriting"] = data["ReadingAndWriting"] * 3 + 200
    data["MathScore"] = data["MathScore"] * 6 + 200

    data = pd.get_dummies(data, columns=["ParentEduc", "WklyStudyHours", "TestPrep", "Gender", "LunchType", "ParentMaritalStatus", "PracticeSport", "IsFirstChild", "TransportMeans"], dtype=int)

    X = data.drop(columns=["MathScore", "ReadingAndWriting", "ReadingScore", "WritingScore"]).to_numpy()
    y_math = data["MathScore"].to_numpy()
    y_rw = data["ReadingAndWriting"].to_numpy()

    return X, y_math, y_rw

def ask_question(question, options, datatype):
    while True:
        answer = input(question)
        if datatype is int:
            try:
                answer = int(answer)
                if answer in options:
                    return answer
                else:
                    print("Enter valid number")
            except TypeError, ValueError:
                print("Enter integer input")
        elif answer in options:
            return answer
        else:
            print("Enter one of the options")

def get_input():
    nrsiblings = ask_question(
        "Hi, this is a SAT score prediction model\n"
        "Enter your number of siblings: ",
        list(range(0, 21)),
        int
    )

    parenteducstatus = ask_question(
        "Enter your parents' highest education level\n"
        "(Unknown, associate's degree, bachelor's degree, high school, master's degree, some college, some high school): ",
        ["Unknown", "associate's degree", "bachelor's degree", "high school", "master's degree", "some college", "some high school"],
        str
    )

    wklystudyhours = ask_question(
        "Enter your weekly study hours\n"
        "(5 - 10, < 5, > 10, Unknown): ",
        ["5 - 10", "< 5", "> 10", "Unknown"],
        str
    )

    testprep = ask_question(
        "Did you complete any types of test prep?\n"
        "(Unknown, completed, none): ",
        ["Unknown", "completed", "none"],
        str
    )

    gender = ask_question(
        "Enter your gender\n"
        "(female, male): ",
        ["female", "male"],
        str
    )

    lunchtype = ask_question(
        "Enter your lunch type\n"
        "(free/reduced, standard): ",
        ["free/reduced", "standard"],
        str
    )

    parentmaritalstatus = ask_question(
        "Enter your parent marital status\n"
        "(divorced, married, single, widowed): ",
        ["divorced", "married", "single", "widowed"],
        str
    )

    practicesport = ask_question(
        "How often do you practice sports?\n"
        "(never, regularly, sometimes): ",
        ["never", "regularly", "sometimes"],
        str
    )

    isfirstchild = ask_question(
        "Are you the first child?\n"
        "(no, yes): ",
        ["no", "yes"],
        str
    )

    transportmeans = ask_question(
        "Enter your transport means\n"
        "(private, school_bus): ",
        ["private", "school_bus"],
        str
    )

    user_data = [{
        'Gender': gender,
        'ParentEduc': parenteducstatus,
        'LunchType': lunchtype,
        'TestPrep': testprep,
        'ParentMaritalStatus': parentmaritalstatus,
        'PracticeSport': practicesport,
        'IsFirstChild': isfirstchild,
        'NrSiblings': nrsiblings,
        'TransportMeans': transportmeans,
        'WklyStudyHours': wklystudyhours
    }]


    user_data = pd.DataFrame(user_data)

    user_data = pd.get_dummies(user_data, columns=["ParentEduc", "WklyStudyHours", "TestPrep", "Gender", "LunchType", "ParentMaritalStatus", "PracticeSport", "IsFirstChild", "TransportMeans"])

    user_data = user_data.reindex(
        columns=[
            "NrSiblings",
            "ParentEduc_Unknown",
            "ParentEduc_associate's degree",
            "ParentEduc_bachelor's degree",
            "ParentEduc_high school",
            "ParentEduc_master's degree",
            "ParentEduc_some college",
            "ParentEduc_some high school",
            "WklyStudyHours_5 - 10",
            "WklyStudyHours_< 5",
            "WklyStudyHours_> 10",
            "WklyStudyHours_Unknown",
            "TestPrep_Unknown",
            "TestPrep_completed",
            "TestPrep_none",
            "Gender_female",
            "Gender_male",
            "LunchType_free/reduced",
            "LunchType_standard",
            "ParentMaritalStatus_divorced",
            "ParentMaritalStatus_married",
            "ParentMaritalStatus_single",
            "ParentMaritalStatus_widowed",
            "PracticeSport_never",
            "PracticeSport_regularly",
            "PracticeSport_sometimes",
            "IsFirstChild_no",
            "IsFirstChild_yes",
            "TransportMeans_private",
            "TransportMeans_school_bus",
        ],
        fill_value=0,
    )

    return user_data

X, y_math, y_rw = prepare_data()

math_model = XGBRegressor(n_estimators=2000, learning_rate=0.01 , max_depth=5, random_state=42)
english_model = XGBRegressor(n_estimators=2000, learning_rate=0.01 , max_depth=5, random_state=42)
math_model.fit(X, y_math)
english_model.fit(X, y_rw)

user_data = get_input()
math_prediction = math_model.predict(user_data)
english_prediction = english_model.predict(user_data)

print(f"Your estimated SAT Math score is {math_prediction}")
print(f"Your predicted SAT Reading and Writing score is {english_prediction}")


#kf = KFold(n_splits=5, shuffle=True, random_state=42)

#math_scores = cross_val_score(model, X, y_math, cv=kf, scoring="neg_root_mean_squared_error")
#math_rmse_scores = - math_scores

#english_scores = cross_val_score(model, X, y_rw, cv=kf, scoring="neg_root_mean_squared_error")
#english_rmse_scores = - english_scores

#print("5 RMSE(Math):", math_rmse_scores.round(0))
#print(f"Average(Math): {math_rmse_scores.mean():.0f}")
#print(f"Standard Deviation(Math): {math_rmse_scores.std():.0f}")
#print("\n-------------------------------\n")
#print("5 RMSE(English):", english_rmse_scores.round(0))
#print(f"Average(English): {english_rmse_scores.mean():.0f}")
#print(f"Standard Deviation(English): {english_rmse_scores.std():.0f}")