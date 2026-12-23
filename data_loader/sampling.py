import math


def video_test_indices(num_frames, sequence_length):
    """Return the first frame of each original evenly spaced test interval."""
    if num_frames < 1:
        raise ValueError("A tracklet must contain at least one frame")
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")

    if num_frames < sequence_length:
        return list(range(num_frames)) + [num_frames - 1] * (sequence_length - num_frames)

    interval = math.ceil(num_frames / sequence_length)
    padded = list(range(num_frames)) + [num_frames - 1] * (interval * sequence_length - num_frames)
    return [padded[interval * step] for step in range(sequence_length)]
