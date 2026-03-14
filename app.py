
# import streamlit as st
# import pickle
# import numpy as np
# import pandas as pd
# import subprocess
# import sys
# import os

# # Function to recreate model if needed
# def recreate_model_if_needed():
#     """Recreate model with current Python environment"""
#     try:
#         st.info("Model compatibility issue detected. Recreating model...")
#         # Show progress
#         progress_bar = st.progress(0)
#         progress_bar.progress(25)
        
#         # Run training script
#         result = subprocess.run([sys.executable, 'train_model.py'], 
#                               capture_output=True, text=True, cwd='.')
#         progress_bar.progress(75)
        
#         if result.returncode == 0:
#             progress_bar.progress(100)
#             st.success("Model recreated successfully! Please refresh the page.")
#             st.stop()
#         else:
#             st.error(f"Failed to recreate model: {result.stderr}")
#             st.stop()
#     except Exception as e:
#         st.error(f"Error recreating model: {e}")
#         st.stop()

# # Function to check model compatibility
# def check_model_compatibility():
#     """Check if model files are compatible"""
#     try:
#         pipe = pickle.load(open('pipe.pkl','rb'))
#         df = pickle.load(open('df.pkl','rb'))
#         return True, pipe, df
#     except Exception as e:
#         return False, None, None

# # Try to load model, recreate if needed
# model_loaded, pipe, df = check_model_compatibility()

# if not model_loaded:
#     recreate_model_if_needed()

# st.title("Laptop Predictor")

# # brand
# company = st.selectbox('Brand',df['Company'].unique())

# # type of laptop
# type = st.selectbox('Type',df['TypeName'].unique())

# # Ram
# ram = st.selectbox('RAM(in GB)',[2,4,6,8,12,16,24,32,64])

# # weight
# weight = st.number_input('Weight of the Laptop')

# # Touchscreen
# touchscreen = st.selectbox('Touchscreen',['No','Yes'])

# # IPS
# ips = st.selectbox('IPS',['No','Yes'])

# # screen size
# screen_size = st.slider('Scrensize in inches', 10.0, 18.0, 13.0)

# # resolution
# resolution = st.selectbox('Screen Resolution',['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])

# #cpu
# cpu = st.selectbox('CPU',df['Cpu brand'].unique())

# hdd = st.selectbox('HDD(in GB)',[0,128,256,512,1024,2048])

# ssd = st.selectbox('SSD(in GB)',[0,8,128,256,512,1024])

# gpu = st.selectbox('GPU',df['Gpu brand'].unique())

# os = st.selectbox('OS',df['os'].unique())

# if st.button('Predict Price'):
#     try:
#         # query
#         ppi = None
#         if touchscreen == 'Yes':
#             touchscreen = 1
#         else:
#             touchscreen = 0

#         if ips == 'Yes':
#             ips = 1
#         else:
#             ips = 0

#         X_res = int(resolution.split('x')[0])
#         Y_res = int(resolution.split('x')[1])
#         ppi = ((X_res**2) + (Y_res**2))**0.5/screen_size
        
#         # Create DataFrame with proper column names
#         query_data = {
#             'Company': [company],
#             'TypeName': [type],
#             'Ram': [ram],
#             'Weight': [weight],
#             'Touchscreen': [touchscreen],
#             'Ips': [ips],
#             'ppi': [ppi],
#             'Cpu brand': [cpu],
#             'HDD': [hdd],
#             'SSD': [ssd],
#             'Gpu brand': [gpu],
#             'os': [os]
#         }
#         query_df = pd.DataFrame(query_data)
        
#         prediction = pipe.predict(query_df)
#         st.title("The predicted price of this configuration is " + str(int(np.exp(prediction[0]))))
#     except Exception as e:
#         st.error(f"Error making prediction: {e}")
#         st.info("This might be due to Python version compatibility. Try running 'python train_model.py' to fix.")





# ***************************************************************************************************








import streamlit as st
import pickle
import numpy as np
import pandas as pd
import subprocess
import sys
import logging

# -------------------- CONFIGURATION --------------------
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide"
)

logging.basicConfig(level=logging.INFO)

# -------------------- MODEL LOADER --------------------
@st.cache_resource
def load_model():
    try:
        pipe = pickle.load(open("pipe.pkl", "rb"))
        df = pickle.load(open("df.pkl", "rb"))
        return pipe, df
    except Exception as e:
        logging.error(f"Model loading failed: {e}")
        return None, None

def recreate_model():
    st.warning("Recreating model due to compatibility issue...")
    result = subprocess.run([sys.executable, "train_model.py"])
    if result.returncode == 0:
        st.success("Model recreated. Please refresh.")
        st.stop()
    else:
        st.error("Model recreation failed.")
        st.stop()

pipe, df = load_model()

if pipe is None:
    recreate_model()

# -------------------- HEADER --------------------
st.title("💻 Laptop Price Prediction System")
st.markdown("### Industrial Machine Learning Deployment Demo")

# -------------------- SIDEBAR INPUT PANEL --------------------
st.sidebar.header("🔧 Configure Laptop Specifications")

company = st.sidebar.selectbox("Brand", df["Company"].unique())
type_name = st.sidebar.selectbox("Type", df["TypeName"].unique())
ram = st.sidebar.selectbox("RAM (GB)", [2,4,6,8,12,16,24,32,64])
weight = st.sidebar.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=1.5)

touchscreen = st.sidebar.selectbox("Touchscreen", ["No","Yes"])
ips = st.sidebar.selectbox("IPS Display", ["No","Yes"])
screen_size = st.sidebar.slider("Screen Size (inches)", 10.0, 18.0, 13.3)

resolution = st.sidebar.selectbox(
    "Screen Resolution",
    ["1920x1080","1366x768","1600x900","3840x2160",
     "3200x1800","2880x1800","2560x1600","2560x1440","2304x1440"]
)

cpu = st.sidebar.selectbox("CPU Brand", df["Cpu brand"].unique())
hdd = st.sidebar.selectbox("HDD (GB)", [0,128,256,512,1024,2048])
ssd = st.sidebar.selectbox("SSD (GB)", [0,8,128,256,512,1024])
gpu = st.sidebar.selectbox("GPU Brand", df["Gpu brand"].unique())
os = st.sidebar.selectbox("Operating System", df["os"].unique())

# -------------------- FEATURE ENGINEERING --------------------
def preprocess_inputs():
    touchscreen_val = 1 if touchscreen == "Yes" else 0
    ips_val = 1 if ips == "Yes" else 0

    X_res = int(resolution.split("x")[0])
    Y_res = int(resolution.split("x")[1])
    ppi = ((X_res**2 + Y_res**2)**0.5) / screen_size

    data = pd.DataFrame({
        "Company": [company],
        "TypeName": [type_name],
        "Ram": [ram],
        "Weight": [weight],
        "Touchscreen": [touchscreen_val],
        "Ips": [ips_val],
        "ppi": [ppi],
        "Cpu brand": [cpu],
        "HDD": [hdd],
        "SSD": [ssd],
        "Gpu brand": [gpu],
        "os": [os]
    })

    return data

# -------------------- MAIN PANEL --------------------
col1, col2 = st.columns([1,1])

with col1:
    st.subheader("📊 Selected Configuration")
    st.write(preprocess_inputs())

with col2:
    st.subheader("💰 Price Prediction")

    if st.button("Predict Price"):
        try:
            input_df = preprocess_inputs()
            prediction = pipe.predict(input_df)
            final_price = int(np.exp(prediction[0]))

            st.success(f"Estimated Price: ₹ {final_price:,}")
            st.metric(label="Predicted Price", value=f"₹ {final_price:,}")

        except Exception as e:
            logging.error(f"Prediction error: {e}")
            st.error("Prediction failed. Check logs.")