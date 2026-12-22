import streamlit as st
import torch
import  torch.nn as nn

# Page configuration

st.set_page_config(
    page_title = "AI Prediction App",
    page_icon = "🤖"
)

st.title("🤖 Deep Learning Prediction App")
st.write("Predict an output using a trained Pytorch model.")

# Recreate the model architecture
model= nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

# Load Saved model
model.load_state_dict(
    torch.load(
        "deployment_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# User input
number = st.number_input(
    "Enter an input number:", value=10.0
)

# Prediction button
if st.button("Predict"):
    input_data = torch.tensor([[number]])

    with torch.no_grad():
        prediction = model(input_data)

    st.success(
        f"Predicted Output:{prediction.item():.2f}"
    )
    