using NPZ
include("../src/MedMNISTClassImbalance.jl")
using .MedMNISTClassImbalance

println("=== SMOKE TEST START ===")

path = "data/breastmnist_64.npz"

# 1. Check file exists
if !isfile(path)
    error("Dataset not found at: $path")
end

println("File found ✔")

# 2. Load dataset
data = npzread(path)

println("Keys: ", keys(data))

# 3. Extract data
trainx = data["train_images"]
trainy = data["train_labels"]

println("Train images: ", size(trainx))
println("Train labels: ", size(trainy))

# 4. Basic sanity checks
println("Pixel range: ", minimum(trainx), " - ", maximum(trainx))

println("Class distribution:")
println("Class 0: ", sum(trainy .== 0))
println("Class 1: ", sum(trainy .== 1))

println("=== RAW DATA OK ✔ ===")

# 5. Test preprocessing (falls vorhanden)
trainx_prep = prepare_images(trainx)

println("After preprocessing:")
println(size(trainx_prep))
println(eltype(trainx_prep))
println("Range: ", minimum(trainx_prep), " - ", maximum(trainx_prep))

println("=== SMOKE TEST PASSED ✔ ===")