import torch



#forward pass is the models first guess, completely random 
#implementing a models first guess using only tensor operations
#y = xw + b 
#x is input, w is the weight, and b is bias, y is models prediction
#our models can change w and b

N = 10 

D_in = 1    #1 input val and 1 output val
D_out = 1

#create input data in shape = N,D_in
X = torch.randn(N,D_in)

#our true relationship is y = 2x + 1
true_w = torch.tensor([[2.0]])
true_b = torch.tensor([1.0])

#calculate true value of y with our data points and some noise
true_y = X @ true_w + true_b + torch.randn(N,D_out) * 0.1


#create a random value for w and b matrices
#IMPORTANT: w is in shape = (D_in,D_out) and b is in shape = (D_out)
w = torch.randn(D_in,D_out, requires_grad=True)
b = torch.randn(D_out,requires_grad=True)

print(f"Inital weight: {w}\n Initial bias: {b}")

learning_rate = 0.001   #step size of gradient descent
epochs = 100000      #how many steps there will be 


for epoch in range(epochs):
    #forward pass: y_hat = x @ w + b
    print(f"epoch: {epoch}")
    y_hat = X @ w + b


    print(f"Prediction (first 3): {y_hat[:3]} \n True vals (first 3): {true_y[:3]}")


    #backward pass: 
    #first, we find the MSE (Mean Squared Error)
    #calculate using element-wise operations
    error = y_hat - true_y
    squared_e = error ** 2
    loss = squared_e.mean()

    print(f"MSE: {loss}")


    #now we change w and b using loss.backward()
    #this populates the .grad attribute for w and b
    loss.backward()

    print(f"Gradient of w: {w.grad}")
    print(f"Gradient of b: {b.grad}")

    #update params 
    
    with torch.no_grad():
        #now we do gradient descent
        #the equation: theta_t+1= theta_t - step * gradient wrt to theta
        #in code: 
        # w_new = w_old - learning_rate * w.grad
        # b_new = b_old - learning_rate * b.grad
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
     
    w.grad.zero_()   #reset gradients back to zero 
    b.grad.zero_()

print(f"Final params w: {w} and b: {b}")