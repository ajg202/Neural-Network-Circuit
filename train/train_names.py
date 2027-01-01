"""Milestone 3: train a network to write names, one character at a time."""

import torch
import torch.nn.functional as F
from nncircuit.qnet import Layer, QNet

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

w1 = (torch.rand(HIDDEN, 81) * 2 - 1).requires_grad_()
b1 = torch.zeros(HIDDEN, requires_grad=True)
w2 = (torch.rand(27, HIDDEN) * 2 - 1).requires_grad_()
b2 = torch.zeros(27, requires_grad=True)
scale = torch.tensor(0.5, requires_grad=True)
optimizer = torch.optim.Adam([w1, b1, w2, b2, scale], lr=0.01)


def to_int(tensor):
    return tensor.detach().round().numpy().astype(int)


def harden(soft, hard, amount):
    return soft + amount * (hard - soft).detach()


def model(x, amount):
    s1 = x @ harden(w1, w1.round(), amount).T + harden(b1, b1.round(), amount)
    hidden = harden(torch.sigmoid(4 * (s1 + 0.5)), (s1 >= 0).float(), amount)
    scores = (hidden @ harden(w2, w2.round(), amount).T + harden(b2, b2.round(), amount))
    return scale * scores


STEPS = 8000
best = 99
for step in range(STEPS + 1):
    amount = min(1, max(0, (step - 1500) / 3000))
    optimizer.param_groups[0]["lr"] = 0.01 * (1 - 0.95 * step / STEPS)   # slow down over time
    batch = train[torch.randint(0, len(train), (1024,))]
    loss = F.cross_entropy(model(X[batch], amount), Y[batch])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        w1.clamp_(-1, 1)
        w2.clamp_(-1, 1)
        if step % 200 == 0:
            test_loss = F.cross_entropy(model(X[test], 1), Y[test]).item()
            if step % 1000 == 0:
                print(step, f"amount {amount:.2f}", f"test loss {test_loss:.3f}")
            if test_loss < best:
                best = test_loss
                QNet("names", 81, [
                    Layer("threshold", to_int(w1), to_int(b1)),
                    Layer("argmax", to_int(w2), to_int(b2)),
                ]).save("models/names.qnet.json")
print("best", round(best, 3))