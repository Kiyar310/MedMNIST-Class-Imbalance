module MedMNISTClassImbalance

export prepare_images,
       prepare_labels,
       class_distribution,
       load_breastmnist,
       make_data_loaders
       
using NPZ
using Flux
using Flux: DataLoader
using Flux: onehotbatch, onecold, logitcrossentropy


"""
prepare_images(images)

converts raw image data from '(N, height, width)' to 
'(height, width, channels, N)' which is the Flux CNN 
format and normalizes pixel values to the range [0, 1].
"""
function prepare_images(images)
    images = permutedims(images, (2, 3, 1)) 
    images = reshape(images, size(images,1), size(images,2), 1, size(images,3))
    return Float32.(images) ./ 255.0f0
end

"""
prepare_labels(labels)

converts raw label data to one-hot encoded format suitable for Flux.
"""
function prepare_labels(labels)
    return onehotbatch(vec(labels), 0:1)
end

"""
class_distribution(labels)

calculates the distribution of classes in the given label data.
"""
function class_distribution(labels)
    flat_labels = vec(labels)

    class0_count = sum(flat_labels .== 0)
    class1_count = sum(flat_labels .== 1)

    return(malignant = class0_count,
           benign = class1_count,
           total = length(flat_labels),
           imbalance_ratio = class0_count / class1_count)
end

"""
load_breastmnist(path = "data/breastmnist_64.npz")

loads the BreastMNIST dataset, prepares the images and labels, 
and returns a dictionary containing training, validation, and 
test sets along with raw labels.
"""
function load_breastmnist(path = "data/breastmnist_64.npz")
    raw = npzread(path)

    trainx = prepare_images(raw["train_images"])
    trainy = prepare_labels(raw["train_labels"])

    valx = prepare_images(raw["val_images"])
    valy = prepare_labels(raw["val_labels"])

    testx = prepare_images(raw["test_images"])
    testy = prepare_labels(raw["test_labels"])

    return(train = (x = trainx, y = trainy),
           val = (x = valx, y = valy),
           test = (x = testx, y = testy),
           raw_labels = (train = vec(raw["train_labels"]),
                         val = vec(raw["val_labels"]),
                         test = vec(raw["test_labels"])))
end

"""
make_data_loaders(data; batchsize=64)

creates DataLoader objects for training, validation, and test sets from the provided data dictionary.
so, basically a helper function.
"""
function make_data_loaders(data; batchsize=64)
    train_loader = DataLoader((data.train.x, data.train.y), batchsize=batchsize, shuffle=true)
    val_loader = DataLoader((data.val.x, data.val.y), batchsize=batchsize, shuffle=false)
    test_loader = DataLoader((data.test.x, data.test.y), batchsize=batchsize, shuffle=false)
    return train_loader, val_loader, test_loader
end

end