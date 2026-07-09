module MedMNISTClassImbalance

include("ModelPrep.jl")
include("cnn.jl")
include("Training.jl")
include("Evaluation.jl")

data = load_breastmnist()

train_loader, val_loader, test_loader = make_data_loaders(data)

model = build_cnn()

train_baseline!(model, train_loader; epochs=10)

results = evaluate(model, test_loader)

println(results)