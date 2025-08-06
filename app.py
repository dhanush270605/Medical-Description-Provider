import pandas as pd
import joblib

clf = joblib.load("medical_condition_model.pkl")
label_encoder = joblib.load("medical_condition_label_encoder.pkl")

sample_input = pd.DataFrame([{
    "drug_name": "doxycycline",
    "generic_name": "doxycycline",
    "drug_classes": "Tetracyclines",
    "rx_otc": "Rx",
    "pregnancy_category": "D",
    "csa": "N",
    "rating": 6.8,
    "activity": 87
}])

pred = clf.predict(sample_input)
predicted_description = label_encoder.inverse_transform(pred)
result = predicted_description[0]

if "Other names:" in result:
    main_condition, aliases = result.split("Other names:", 1)
    main_condition = main_condition.strip()
    alias_list = [a.strip() for a in aliases.split(";") if a.strip()]
else:
    main_condition = result.strip()
    alias_list = []

print("Predicted Medical Condition:", main_condition)

if alias_list:
    print("Also known as:")
    for i, alias in enumerate(alias_list, 1):
        print(f"{i}) {alias}")

