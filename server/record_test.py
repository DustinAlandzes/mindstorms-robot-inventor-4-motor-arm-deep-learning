import numpy as np

from server.record import features
from server.policy import dataset_image


def test_dataset_image_matches_the_recorded_feature_shape():
    webcam = np.zeros((720, 1280, 3), np.uint8)
    assert dataset_image(webcam).shape == features()["observation.images.front"]["shape"]
