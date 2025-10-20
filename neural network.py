# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
from matplotlib import pyplot as plt

# %%
np.random.seed(0)

x1 = np.linspace(start = -3, stop = 3, num = 1000)

x2 = np.linspace(start = 1, stop = 4, num = 1000)

y1 = 3*x1 + 4*x2**2 + np.random.normal(loc = 0, scale = 3, size = x1.size)

y2 = -2*x2**2 - 10*x1 - np.random.normal(loc = 0, scale = 5, size = x1.size)


# %%
class MyModule(nn.Module): # use one model for 2 outputs

    def __init__(self, hidden_size):
        super(MyModule, self).__init__() # initialize module, 2 hidden layers with different activation functions

        self.hidden_layer = nn.Sequential( # multiple steps with hidden layers (sequence of layers)
            nn.Linear(2, hidden_size), 
            nn.Sigmoid(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(), 
            nn.Linear(hidden_size, 2)
        )
    
    def forward(self, input):
        y_predicted = self.hidden_layer(input)
        return y_predicted

# %%
X = np.matrix([x1, x2]) # matrix
X.shape
X = X.T
X
X.shape

# %%
x_torch = torch.from_numpy(X).float()
x_torch

# %%
# y_torch = torch.from_numpy(y).reshape(-1,1).float()
# y_torch

# matrix y1, y2

Y = np.matrix([y1, y2])
Y = Y.T
Y.shape
y_torch = torch.from_numpy(Y).float()
y_torch

# %%
y_torch.shape

# %%
# initialize model
model = MyModule(4) 

# loss function
loss_fn = nn.MSELoss() # find out why it still returns one value, what equation is used for 2 dimensions

# optimizer
optimizer = optim.Adam(model.parameters(), lr = 0.1)

# number of iterations
n_iterations = 500

# %%
# training loop

loss_history = []

for i in range(n_iterations):
    optimizer.zero_grad()

    # forward step
    y_predicted = model(x_torch)
    loss = loss_fn(y_torch, y_predicted)
    
    # backward step
    loss.backward()

    # step function
    optimizer.step()

    loss_history.append(loss.detach().numpy())

plt.plot(loss_history)


# %%
y_predicted.size()

# %%
y_predicted

# %%
# evaluate model

model.eval()

y_predicted = model(x_torch)
y_predicted = y_predicted.detach().numpy()

y = y_torch.detach().numpy()

# %%
# visualize outcome - x1, x2, y1, y2 on multiple graph(s), maximum two graphs

plt.scatter(y1, y_predicted[:, 0])
plt.axline((0,0), slope = 1, c = "red")

# %%
plt.scatter(y2, y_predicted[:, 1])
plt.axline((0,0), slope = 1, c = "red")


