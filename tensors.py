import torch

data = [[1,2,30],[4,5,6]]

my_tensor = torch.tensor(data)

print(my_tensor)

shape = (2,3,5)

ones = torch.ones(shape)
zeros = torch.zeros(shape)
random = torch.randn(shape)

print(f"ones: {ones} \n zeros: {zeros}\n rand: {random}")

template = torch.tensor([[1,2], [3,4]])

diddy = torch.randn_like(template, dtype = float)

print(f"temp: {template} \n diddy: {diddy}")

#tensors have 3 attributes: shape, dtype, device

tensor = torch.randn(2,3)

print(f"Shape: {tensor.shape}\n Dtype: {tensor.dtype}\n Device: {tensor.device}")

#requires grad turns on gradient setting
w = torch.tensor([[1,0],[2,0]], dtype=float, requires_grad = True )


a = torch.tensor(2.0, requires_grad = True)
b = torch.tensor(3.0, requires_grad = True)
x = torch.tensor(4.0, requires_grad = True)

y = a + b    #2+ 3 = 5

z = x * y  # 4 * 5 = 20

print(f"result: {z}")
#grad_fm is what operation created it
print(f"grad_fn for z: {z.grad_fn}")