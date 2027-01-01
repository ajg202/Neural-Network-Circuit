"""Milestone 3: train a network to write names, one character at a time."""

import torch
import torch.nn.functional as F

CHARS = ".abcdefghijklmnopqrstuvwxyz"    # "." marks the start and end of a name
HIDDEN = 64

# every example: 3 characters in, the next character out
contexts = []
targets = []
for name in open("data/names.txt").read().split():
    context = [0, 0, 0]
    for ch in name + ".":
        target = CHARS.index(ch)
        contexts.append(context)
        targets.append(target)
        context = context[1:] + [target]
print("examples:", len(targets))

X = F.one_hot(torch.tensor(contexts), 27).reshape(-1, 81).float()
Y = torch.tensor(targets)

# keep 10% aside to test on examples the network never trained on
torch.manual_seed(0)
order = torch.randperm(len(X))
cut = int(0.9 * len(X))
train, test = order[:cut], order[cut:]

w1 = (torch.rand(81, HIDDEN) * 2 - 1).requires_grad_()
b1 = torch.zeros(HIDDEN, requires_grad=True)
w2 = (torch.rand(27, HIDDEN) * 2 - 1).requires_grad_()
b2 = torch.zeros(27, requires_grad=True)
optimizer = torch.optim.Adam([w1, b1, w2, b2], lr=0.01)


def model(x):
    hidden = torch.sigmoid(x @ w1 + b1)
    return hidden @ w2.T + b2


for step in range(5001):
    batch = train[torch.randint(0, len(train), (1024,))]
    loss = F.cross_entropy(model(X[batch]), Y[batch])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        with torch.no_grad():
            print(step, f"test loss {F.cross_entropy(model(X[test]), Y[test]).item():.3f}")

# write some names
for _ in range(10):
    context = [0, 0, 0]
    name = ""
    while True:
        x = F.one_hot(torch.tensor(context), 27).reshape(1, 81).float()
        chances = F.softmax(model(x), dim=1)
        i = torch.multinomial(chances, 1).item()
        if i == 0:
            break
        name += CHARS[i]
        context = context[1:] + [i]
    print(name)