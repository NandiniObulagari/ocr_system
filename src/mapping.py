def load_emnist_mapping(mapping_path):
    """
    Load EMNIST mapping file
    Returns dictionary: {class_id: character}
    """

    mapping = {}

    with open(mapping_path, "r") as f:
        for line in f:
            class_id, ascii_code = line.strip().split()
            mapping[int(class_id)] = chr(int(ascii_code))

    return mapping