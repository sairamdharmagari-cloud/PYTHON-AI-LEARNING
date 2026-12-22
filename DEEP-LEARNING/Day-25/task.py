import torch
import torch.nn as  nn
import torch.optim as optim

X = torch.arange(1,101).float().reshape(-1,1)
y = 4* X + 3

model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 500

for epoch in range(epochs):

    predictions= model(X)

    loss = loss_function(predictions , y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 100 ==0 :

        print(
            f"Epoch[{epoch +1}/{epochs}]"
            f"Loss: {loss.item():.6f}"
        )

torch.save(model.state_dict(), "task_model.pth")

print("\n Model saved sucessfully")

model.eval()

with torch.no_grad():
    test_input = torch.tensor([[10.0]])
    prediction = model(test_input)

print("Input:", test_input.item())
print("Predicted output:", prediction.item())
print("Expected output:", 43 )

import streamlit as st

st.set_page_config(
    page_title="AI Prediction App",
    page_icon="🤖"
)

st.title("🤖 Deep Learning Prediction App")

st.write("Predict an output using a trained PyTorch model.")

nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

model.load_state_dict(
    torch.load(
        "task_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

number = st.number_input(
    "Enter a number", value=10.0
)

if st.button("Predict"):

    input_data = torch.tensor([[number]])

    with torch.no_grad():
        prediction = model(input_data)

    st.success(
        f"Predicted Output:, {prediction.item():. 4f}"
    )

    st.write("Expected Output:" , 4 * number + 3)
