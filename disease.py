import streamlit as st
import numpy as np
import joblib

# Load models
liver_model = joblib.load("C:/Users/Ajaykarthick/OneDrive/Desktop/md t16/.venv/etc/jupyter/liver_model.pkl")
kidney_model = joblib.load("C:/Users/Ajaykarthick/OneDrive/Desktop/md t16/.venv/etc/jupyter/kidney_model.pkl")
parkinson_model = joblib.load("C:/Users/Ajaykarthick/OneDrive/Desktop/md t16/.venv/etc/jupyter/parkinsons_model.pkl")

st.set_page_config(page_title="Multiple Disease Prediction", layout="centered")

st.title("Multiple Disease Prediction System")

option = st.sidebar.selectbox("Choose Prediction Model", 
                              ("Liver Disease", "Kidney Disease", "Parkinson's Disease"))

#  LIVER DISEASE
if option == "Liver Disease":
    st.header("Liver Disease Prediction")

    age = st.number_input("Age", min_value=1)
    gender = st.selectbox("Gender", ['Male', 'Female'])
    gender_value = 1 if gender == 'Male' else 0
    total_bilirubin = st.number_input("Total Bilirubin")
    direct_bilirubin = st.number_input("Direct Bilirubin")
    alkaline_phosphotase = st.number_input("Alkaline Phosphotase")
    alamine_aminotransferase = st.number_input("Alamine Aminotransferase")
    aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase")
    total_proteins = st.number_input("Total Proteins")
    albumin = st.number_input("Albumin")
    albumin_globulin_ratio = st.number_input("Albumin and Globulin Ratio")

    if st.button("Predict Liver Disease"):
        liver_input = np.array([[age, gender_value, total_bilirubin, direct_bilirubin,
                                 alkaline_phosphotase, alamine_aminotransferase,
                                 aspartate_aminotransferase, total_proteins,
                                 albumin, albumin_globulin_ratio]])
        result = liver_model.predict(liver_input)
        st.success("Liver Disease Detected" if result[0] == 1 else "No Liver Disease Detected")

#  KIDNEY DISEASE
elif option == "Kidney Disease":
    st.header("Kidney Disease Prediction")

    age = st.number_input("Age", min_value=0)
    bp = st.number_input("Blood Pressure")
    sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025])
    al = st.number_input("Albumin", min_value=0)
    su = st.number_input("Sugar", min_value=0)

    rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
    pc = st.selectbox("Pus Cell", ["normal", "abnormal"])
    pcc = st.selectbox("Pus Cell Clumps", ["present", "notpresent"])
    ba = st.selectbox("Bacteria", ["present", "notpresent"])

    bgr = st.number_input("Blood Glucose Random")
    bu = st.number_input("Blood Urea")
    sc = st.number_input("Serum Creatinine")
    sod = st.number_input("Sodium")
    pot = st.number_input("Potassium")
    hemo = st.number_input("Hemoglobin")
    pcv = st.number_input("Packed Cell Volume")
    wc = st.number_input("White Blood Cell Count")
    rc = st.number_input("Red Blood Cell Count")

    htn = st.selectbox("Hypertension", ["yes", "no"])
    dm = st.selectbox("Diabetes Mellitus", ["yes", "no"])
    cad = st.selectbox("Coronary Artery Disease", ["yes", "no"])
    appet = st.selectbox("Appetite", ["good", "poor"])
    pe = st.selectbox("Pedal Edema", ["yes", "no"])
    ane = st.selectbox("Anemia", ["yes", "no"])

    def map_input(val, mapping):
        return mapping.get(val, 0)

    rbc = map_input(rbc, {"normal": 0, "abnormal": 1})
    pc = map_input(pc, {"normal": 0, "abnormal": 1})
    pcc = map_input(pcc, {"notpresent": 0, "present": 1})
    ba = map_input(ba, {"notpresent": 0, "present": 1})
    htn = map_input(htn, {"no": 0, "yes": 1})
    dm = map_input(dm, {"no": 0, "yes": 1})
    cad = map_input(cad, {"no": 0, "yes": 1})
    appet = map_input(appet, {"good": 0, "poor": 1})
    pe = map_input(pe, {"no": 0, "yes": 1})
    ane = map_input(ane, {"no": 0, "yes": 1})

    if st.button("Predict Kidney Disease"):
        input_data = np.array([[age, bp, sg, al, su, rbc, pc, pcc, ba,
                                bgr, bu, sc, sod, pot, hemo, pcv, wc,
                                rc, htn, dm, cad, appet, pe, ane]])
        prediction = kidney_model.predict(input_data)[0]
        if prediction == 1:
            st.error("The person is likely to have kidney disease.")
        else:
            st.success("The person is unlikely to have kidney disease.")

#  PARKINSON’S DISEASE 
elif option == "Parkinson's Disease":
    st.header("Parkinson's Disease Prediction")

    fo = st.number_input("MDVP:Fo(Hz)")
    fhi = st.number_input("MDVP:Fhi(Hz)")
    flo = st.number_input("MDVP:Flo(Hz)")
    jitter_percent = st.number_input("MDVP:Jitter(%)")
    shimmer = st.number_input("Shimmer")
    hnr = st.number_input("HNR")
    rpde = st.number_input("RPDE")

    if st.button("Predict Parkinson's Disease"):
        parkinsons_input = np.array([[fo, fhi, flo, jitter_percent, shimmer, hnr, rpde]])
        result = parkinson_model.predict(parkinsons_input)
        st.success("Parkinson’s Disease Detected" if result[0] == 1 else "No Parkinson’s Disease Detected")

