import torch 

a = torch.tensor([[1,2],[3,4]])
b = torch.tensor([[5,6],[7,8]])


# '*' is element wise multiplication. The two tensors have to be the exact same shape
element_wise = a * b

print(element_wise)

#'@' is matrix multiplication.

matrix_product = a @ b
print(matrix_product)


#------------reduction operations--------------
scores = torch.tensor([[1,2,3],[5,6,7]], dtype = float)

avg = scores.mean()

print(f"overall score: {avg}")

#shape (row,col)
#shape (depth, row, col) so a colour image wouild be (3,image width, image height)
#shape (number, depth, row, col) so batch of 32 color images are (32, 3, width, heioght)



avg_per_col = scores.mean(dim = 0)  #outputs row vector, dim = 0 means collapsing the row

avg_per_row = scores.mean(dim=1) #output is a col vector, dim = 1 means collapsing the col
 
print(f"row: {avg_per_row} \n col: {avg_per_col}")



x = torch.arange(12)   #.arange arranges 12 entries 
x = x.reshape(3,4)

col_2 = x[:,2]   #ALL rows, col2 
row_2 = x[2, :]  #ALL cols, row2

print(x)
print(col_2)
print(row_2)

scores = torch.tensor([
    [10,0,5,20,1],
    [1,30,2,5,0]
]
)
best = torch.argmax(scores)
best_row = torch.argmax(scores, dim = 1) #look at each column in a row and find the highest
best_col = torch.argmax(scores, dim = 0) # look at each row in a col

print(f"best: {best} \n best row: {best_row}\n best_col: {best_col}")



data = torch.tensor([
    [10,11,12,13],
    [20,21,22,23],
    [30,31,32,33]
])

select = torch.tensor([[0],[1],[3]])

selected = torch.gather(data, dim = 1,index= select)  #dim1 is so that it gatehrs from each row instead of cols (dim = 0    )

print(selected)