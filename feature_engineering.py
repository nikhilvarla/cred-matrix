
def add_features(data):
    data = data.copy()

    data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
    data["Credit_Score_sq"] = data["Credit_Score"] ** 2

    data = data.drop(columns=["DTI_Ratio", "Credit_Score"])

    return data
