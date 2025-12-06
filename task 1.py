import torch


inputs = torch.tensor([[0., 0., 1.],
                       [1., 1., 1.],
                       [1., 0., 1.],
                       [0., 1., 1.]])

outputs = torch.tensor([[0.], [1.], [1.], [0.]])


torch.manual_seed(1)
weights = torch.randn(3, 1, requires_grad=True)

learning_rate = 1.0

for i in range(10000):
    
    output = torch.sigmoid(inputs @ weights)
    
    
    loss = ((outputs - output) ** 2).mean()

    
    loss.backward()
    
 
    with torch.no_grad():
        weights -= learning_rate * weights.grad
        weights.grad.zero_()


test = torch.tensor([1., 1., 0.])
print((torch.sigmoid(test @ weights)).item())
