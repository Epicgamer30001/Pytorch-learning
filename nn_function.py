import torch 

import torch



#forward pass is the models first guess, completely random 
#implementing a models first guess using only tensor operations
#y = xw + b 
#x is input, w is the weight, and b is bias, y is models prediction
#our models can change w and b

N = 1000 

D_in = 1    #1 input val and 1 output val
D_out = 1

#create input data in shape = N,D_in
X = torch.randn(N,D_in)

#our true relationship is y = 2x + 1
true_w = torch.tensor([[2.0]])
true_b = torch.tensor([1.0])

#torch.nn.Linear creates the w and b tensors with required_grad = True 
linear_layer = torch.nn.Linear(in_features = D_in, out_features = D_out)

print(f"Layer's weight: {linear_layer.weight}")
print(f"Layer's bias: {linear_layer.bias}")

#linear_layer(X) does the forward pass with X as the data
y_hat_nn = linear_layer(X)



#RELU function is y = x when x > 0, but y= 0 at x < 0

relu = torch.nn.ReLU()

#GeLU is simular but more curvy
gelu = torch.nn.GELU()

#this is for last layer where everything is convert to a probability that sums to 1 
soft = torch.nn.Softmax(dim=-1)

#sigmoid function
sig = torch.nn.Sigmoid()

sample_data = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])

activated_data = relu(sample_data)
activated_data2 = gelu(sample_data)
last_data = soft(sample_data)
sig_data = sig(sample_data)
print(f"original: {sample_data}")
print(f"relu data: {activated_data}")

print(f"gelu data: {activated_data2}")

print(f"last_layer: {last_data}, sum: {last_data.sum()}")

print(f"sigmoid data: {sig_data}")



#nn.embedding: a lookup table for words
vocab_size = 10
embedding_dim = 3 #each word will have a corresponding 3d vector

embedding_layer = torch.nn.Embedding(vocab_size,embedding_dim)

#nn.layernorm: prevents unstable values from blowing up or vanishing
norm_layer = torch.nn.LayerNorm(normalized_shape=3)
input_features = torch.tensor([[[1.0,2.0,3.0], [4.0,5.0,6.0]]])
normalized_features = norm_layer(input_features)

print(f"Mean: {normalized_features.mean(dim=-1)}")
print(f"Std dev: {normalized_features.std(dim=-1)}")


#nn.dropout: prevents overfitting by randomly zeroing out random neurons
dropout_layer = torch.nn.Dropout(p=0.5)
input_tensor = torch.ones(1,10)

#activate dropout when training
dropout_layer.train()
output_during_train = dropout_layer(input_tensor)

#deactivate dropout when trianing
dropout_layer.eval()
output_during_eval = dropout_layer(input_tensor)

print(f"training: {output_during_train}")
print(f"eval: {output_during_eval}")

