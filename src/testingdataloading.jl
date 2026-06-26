using NPZ

    data = npzread("data/breastmnist_64.npz")                                                                                                                                                           

println("Keys in the NPZ file: ", keys(data))

trainx = data["train_images"]
trainy = data["train_labels"]

println("Training data shape: ", size(trainx))
println("Training labels shape: ", size(trainy))

class_names = ["malignant", "benign"]
Class0_count = sum(trainy .== 0)
Class1_count = sum(trainy .== 1)

println("Number of samples in Class 0 (malignant): ", Class0_count)
println("Number of samples in Class 1 (benign): ", Class1_count)

