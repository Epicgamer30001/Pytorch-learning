import torch.optim as optim
import torch.nn as nn
import torch

from nn_module import LinearRegressionModel
#automatic forward pass and backprop


model = LinearRegressionModel(in_features=1,out_features=1)


learning_rate = 0.01

#create adam optimizer
#pass model.params
optimizer = optim.Adam(model.parameters(),lr = learning_rate)

#crease loss function
loss_fn = nn.MSELoss()

#the three lines 

optimizer.zero_grad() #reset gradients

loss.backward(y_real,y_hat)   #backprop

optimizer.step()    #does the step 





