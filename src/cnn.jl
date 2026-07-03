using Flux

"""
    build_cnn()

Creates the baseline convolutional neural network used for BreastMNIST.
"""
function build_cnn()
    Chain(
        Conv((3,3), 1 => 16, relu; pad=SamePad()),
        MaxPool((2,2)),
        Conv((3,3), 16 => 32, relu; pad=SamePad()),
        MaxPool((2,2)),
        Flux.flatten,
        Dense(16*16*32, 128, relu),
        Dense(128, 2)
    )
end