using NPZ
using Flux
using Flux: DataLoader
using Flux: onehotbatch, onecold, logitcrossentropy

data = npzread("data/breastmnist_64.npz")

function prepare_data(data)
    data = permutedims(data, (3, 2, 1)) 
    data = reshape(data, size(data,1), size(data,2), 1, size(data,3))
    return Float32.(data) ./ 255.0f0
end

trainx = prepare_data(data["train_images"])
trainy = onehotbatch(vec(data["train_labels"]), 0:1)

valx = prepare_data(data["val_images"])
valy = onehotbatch(vec(data["val_labels"]), 0:1)

testx = prepare_data(data["test_images"])
testy = onehotbatch(vec(data["test_labels"]), 0:1)
    # println("Size of train_x: ", size(trainx))                                                                                                                                                      
    # println("Size of train_y: ", size(trainy))                                                                                                                                                      
    # println("Size of val_x: ", size(val_x))                                                                                                                                                          
    # println("Size of val_y: ", size(val_y))   

train_loader = DataLoader((trainx, trainy), batchsize=64, shuffle=true)
val_loader = DataLoader((valx, valy), batchsize=64)



println("Training data shape for Flux: ", size(trainx))
println("Training labels shape for Flux: ", size(trainy))
