def add_index_to_dataset(data_set):
    """Adds a 'row_id' field to each split in the dataset, containing the index of each sample."""
    data_set = data_set.map(
        lambda _, idx: {"row_id": idx},
        with_indices=True
    )
    return data_set['row_id']
