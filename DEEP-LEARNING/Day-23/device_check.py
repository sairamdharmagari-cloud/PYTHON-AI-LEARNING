import torch

print("PyTorch Version:", torch.__version__)

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print("CUDA Available:", cuda_available)

if cuda_available:

    print("GPU Name:", torch.cuda.get_device_name(0))
    print("Num of GPUs :",torch.cuda.device_count())
    print("CUDA Version:" , torch.version.cuda)

    device = torch.device("cuda")

else:

    print("GPU not available. Using CPU.")

    device = torch.device("cpu")

print("Selected Device:", device)

# -----------------------------------------------------------------

print("\n Move tensors to GPU")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Create Tensor

x = torch.tensor([1.0 ,2.0 ,3.0])

# Move tensor to selected device
x = x.to(device)

print("Tensoe:", x)
print("Tensor Device:", x.device)
