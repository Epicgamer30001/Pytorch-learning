import torch


class LinearRegressionModel(torch.nn.Module):
    def __init__(self,in_features,out_features):
        super().__init__()
        self.linear_layer = torch.nn.Linear(in_features,out_features)

    def forward(self,x):
        return self.linear_layer(x)


if __name__ == "__main__":
    model = LinearRegressionModel(in_features = 1, out_features = 1)

    print("model architecture")
    print(model)


model = LinearRegressionModel(in_features=1,out_features=1)

print(f"Model Archiecture: \n {model} ")