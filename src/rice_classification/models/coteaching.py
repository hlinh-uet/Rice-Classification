import torch
import torch.nn.functional as F


def get_forget_rate(epoch, noise_rate, num_gradual=10):
    return noise_rate if epoch >= num_gradual else (epoch / num_gradual) * noise_rate


def loss_asymmetric_coteaching(logits1, logits2, labels, forget_rate):
    loss1 = F.cross_entropy(logits1, labels, reduction="none")
    loss2 = F.cross_entropy(logits2, labels, reduction="none")

    ind1_sorted = torch.argsort(loss1)
    ind2_sorted = torch.argsort(loss2)

    remember_rate = 1.0 - forget_rate
    num_remember = max(1, int(remember_rate * len(labels)))

    ind1_update = ind1_sorted[:num_remember]
    ind2_update = ind2_sorted[:num_remember]

    loss1_update = F.cross_entropy(logits1[ind2_update], labels[ind2_update])
    loss2_update = F.cross_entropy(logits2[ind1_update], labels[ind1_update])
    return loss1_update, loss2_update
