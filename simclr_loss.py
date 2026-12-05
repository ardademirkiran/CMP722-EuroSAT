import torch
import torch.nn.functional as F


def nt_xent_loss(z1, z2, temperature=0.5):

    batch_size = z1.shape[0]

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    z = torch.cat([z1, z2], dim=0)

    similarity = torch.matmul(z, z.T) / temperature

    mask = torch.eye(
        2 * batch_size,
        dtype=torch.bool,
        device=z.device
    )

    similarity = similarity.masked_fill(
        mask, float("-inf")
    )

    targets = torch.arange(
        2 * batch_size,
        device=z.device
    )

    targets = (targets + batch_size) % (2 * batch_size)

    loss = F.cross_entropy(similarity, targets)

    return loss