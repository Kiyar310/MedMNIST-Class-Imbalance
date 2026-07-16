using Flux: DataLoader
using Random: MersenneTwister, shuffle

"""
    oversample_training_data(data; minority_class=0, majority_class=1, seed=42)

Create a new training split where the minority class is duplicated until it has
the same number of samples as the majority class. Validation and test data stay unchanged.
"""
function oversample_training_data(data; minority_class=0, majority_class=1, seed=42)
    rng = MersenneTwister(seed)

    labels = data.raw_labels.train

    minority_indices = findall(labels .== minority_class)
    majority_indices = findall(labels .== majority_class)

    majority_count = length(majority_indices)
    minority_count = length(minority_indices)

    repeated_minority = repeat(minority_indices, ceil(Int, majority_count / minority_count))
    oversampled_minority = repeated_minority[1:majority_count]

    sampled_indices = shuffle(rng, vcat(majority_indices, oversampled_minority))

    trainx = data.train.x[:, :, :, sampled_indices]
    trainy = data.train.y[:, sampled_indices]
    train_labels = labels[sampled_indices]

    return (
        train = (x = trainx, y = trainy),
        val = data.val,
        test = data.test,
        raw_labels = (
            train = train_labels,
            val = data.raw_labels.val,
            test = data.raw_labels.test
        )
    )
end

"""
    undersample_training_data(data; minority_class=0, majority_class=1, seed=42)

Create a new training split where the majority class is randomly reduced to the
same number of samples as the minority class. Validation and test data stay unchanged.
"""
function undersample_training_data(data; minority_class=0, majority_class=1, seed=42)
    rng = MersenneTwister(seed)

    labels = data.raw_labels.train

    minority_indices = findall(labels .== minority_class)
    majority_indices = findall(labels .== majority_class)

    minority_count = length(minority_indices)

    undersampled_majority = shuffle(rng, majority_indices)[1:minority_count]
    sampled_indices = shuffle(rng, vcat(minority_indices, undersampled_majority))

    trainx = data.train.x[:, :, :, sampled_indices]
    trainy = data.train.y[:, sampled_indices]
    train_labels = labels[sampled_indices]

    return (
        train = (x = trainx, y = trainy),
        val = data.val,
        test = data.test,
        raw_labels = (
            train = train_labels,
            val = data.raw_labels.val,
            test = data.raw_labels.test
        )
    )
end

"""
    make_sampling_data_loaders(data; batchsize=64)

Create Flux DataLoaders from sampled data.
"""
function make_sampling_data_loaders(data; batchsize=64)
    train_loader = DataLoader((data.train.x, data.train.y), batchsize=batchsize, shuffle=true)
    val_loader = DataLoader((data.val.x, data.val.y), batchsize=batchsize, shuffle=false)
    test_loader = DataLoader((data.test.x, data.test.y), batchsize=batchsize, shuffle=false)

    return train_loader, val_loader, test_loader
end