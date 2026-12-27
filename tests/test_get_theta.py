import math

import torch

from fastopic._fastopic import fastopic


def test_get_theta_with_distant_documents():
    model = fastopic(num_topics=2)
    model.topic_embeddings = torch.nn.Parameter(torch.eye(2))

    # Squared distances 242 and 244 both give zero after exp(-d) in float32.
    docs = torch.tensor([[12., 11.], [11., 12.]])
    theta = model.get_theta(docs, torch.eye(2))

    # The symmetric training set gives both topics the same normalizer.
    p = 1 / (1 + math.exp(-2))
    torch.testing.assert_close(theta, torch.tensor([[p, 1 - p], [1 - p, p]]))


def test_get_theta_with_distant_training_documents():
    model = fastopic(num_topics=2)
    model.topic_embeddings = torch.nn.Parameter(torch.eye(2))

    # The query and the training point both favor the first topic by a
    # squared-distance difference of 2, so their effects cancel.
    docs = torch.tensor([[1., 0.]])
    train = torch.tensor([[12., 11.]])
    theta = model.get_theta(docs, train)

    torch.testing.assert_close(theta, torch.tensor([[0.5, 0.5]]))
